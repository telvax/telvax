//! Lowering of the phase-1 table operations to the runtime's C ABI.
//!
//! A `Table[Row]` or a dynamic `Frame` is one opaque pointer in the IR. Every lowered call is a
//! `tv_nt_call` into `telvax_runtime::native_table`, which reuses the interpreter's Arrow kernels,
//! so null and temporal semantics cannot drift. Anything outside the phase-1 set is reported with
//! the source span of the construct; the whole function is rejected rather than silently slower.

use super::*;
use telvax_hir::Prim;
use telvax_hir::hir::Lit;

/// The table operations lowered natively. Closure-taking `filter` and `with_column` are lowered by
/// serialising a restricted closure grammar into the ABI call; anything else is diagnosed.
pub(super) fn is_supported(path: &[String]) -> bool {
    let Some(name) = path.last().map(String::as_str) else {
        return false;
    };
    matches!(
        name,
        "read_csv"
            | "len"
            | "head"
            | "tail"
            | "sort_by"
            | "sort_by_desc"
            | "select"
            | "dropna"
            | "group_by"
            | "filter"
            | "with_column"
            | "sum"
            | "mean"
            | "concat"
            | "describe"
            | "to_json"
    ) && path.starts_with(&["std".to_string()])
        && matches!(path.get(1).map(String::as_str), Some("table" | "frame"))
}

/// The name the runtime dispatcher expects. `std.frame.to_json` is handled inside the runtime.
fn op_name(path: &[String]) -> &str {
    path.last().map(String::as_str).unwrap_or("")
}

fn prim_name(p: Prim) -> &'static str {
    match p {
        Prim::I8 => "i8",
        Prim::I16 => "i16",
        Prim::I32 => "i32",
        Prim::I64 => "i64",
        Prim::U8 => "u8",
        Prim::U16 => "u16",
        Prim::U32 => "u32",
        Prim::U64 => "u64",
        Prim::F16 => "f16",
        Prim::BF16 => "bf16",
        Prim::F32 => "f32",
        Prim::F64 => "f64",
        Prim::Bool => "bool",
        Prim::Str => "String",
        Prim::Date => "Date",
        Prim::Timestamp => "Timestamp",
    }
}

impl<'c, 'p> Cx<'c, 'p> {
    /// A schema as JSON: `{"name": "...", "fields": [["col", "i64"], ...]}`. JSON avoids
    /// delimiter collisions with the synthetic row names the checker makes for `group_by`.
    fn schema_text(&self, name: &str) -> Result<String, String> {
        let def = self
            .struct_def(name)
            .ok_or_else(|| format!("unknown table row type `{name}`"))?;
        let mut fields = Vec::new();
        for (n, ty) in &def.fields {
            let (inner, nullable) = match ty {
                Ty::Option(inner) => (&**inner, true),
                other => (other, false),
            };
            let Ty::Prim(p) = inner else {
                return Err(format!("column `{n}` of `{name}` is not a primitive"));
            };
            fields.push(serde_json::json!([
                n,
                format!("{}{}", prim_name(*p), if nullable { "?" } else { "" })
            ]));
        }
        Ok(serde_json::json!({ "name": name, "fields": fields }).to_string())
    }
}

/// The flattened JSON form of an argument. A string is a `serde_json` string, an integer a number,
/// a `List[Text]` an array. Everything becomes a string constant in the generated module, so no
/// runtime allocation is needed to assemble the call.
fn json_arg(j: &serde_json::Value) -> String {
    serde_json::to_string(j).expect("a JSON value")
}

/// Serialise the supported closure grammar. The runtime evaluates this AST against Arrow cells
/// with the interpreter's own value operations. Anything outside the grammar is rejected here with
/// the exact source span, so an unsupported closure body never falls back silently.
fn closure_expr(e: &hir::Expr, row: LocalId) -> Result<serde_json::Value, (&'static str, Span)> {
    let j = match &e.kind {
        ExprKind::Lit(Lit::Int(n)) => serde_json::json!({ "k": "i", "v": n }),
        ExprKind::Lit(Lit::Float(x)) => serde_json::json!({ "k": "f", "v": x }),
        ExprKind::Lit(Lit::Str(s)) => serde_json::json!({ "k": "s", "v": s }),
        ExprKind::Lit(Lit::Bool(b)) => serde_json::json!({ "k": "b", "v": b }),
        ExprKind::Field { base, name } if matches!(&base.kind, ExprKind::Local(id) if *id == row) =>
        {
            serde_json::json!({ "k": "c", "n": name })
        }
        ExprKind::Binary { op, lhs, rhs } => serde_json::json!({
            "k": "o", "op": format!("{op:?}"),
            "l": closure_expr(lhs, row)?, "r": closure_expr(rhs, row)?,
        }),
        ExprKind::Unary { op, expr } => serde_json::json!({
            "k": "u", "op": format!("{op:?}"), "e": closure_expr(expr, row)?,
        }),
        ExprKind::If {
            cond,
            then,
            otherwise,
        } if then.stmts.is_empty() => {
            let no = match otherwise.as_deref() {
                Some(hir::Expr {
                    kind: ExprKind::Block(b),
                    ..
                }) if b.stmts.is_empty() => b
                    .tail
                    .as_deref()
                    .map(|t| closure_expr(t, row))
                    .transpose()?,
                Some(other) => Some(closure_expr(other, row)?),
                None => None,
            };
            serde_json::json!({
                "k": "if", "c": closure_expr(cond, row)?,
                "t": then.tail.as_deref().map(|t| closure_expr(t, row)).transpose()?,
                "e": no,
            })
        }
        ExprKind::EnumCtor {
            enum_name,
            variant,
            args,
        } if enum_name == "Option" && variant == "Some" && args.len() == 1 => {
            serde_json::json!({ "k": "some", "e": closure_expr(&args[0], row)? })
        }
        ExprKind::EnumCtor {
            enum_name,
            variant,
            args,
        } if enum_name == "Option" && variant == "None" && args.is_empty() => {
            serde_json::json!({ "k": "none" })
        }
        ExprKind::If { .. } => return Err(("a closure `if` with statements", e.span.clone())),
        other => {
            let _ = other;
            return Err(("an unsupported closure expression", e.span.clone()));
        }
    };
    Ok(j)
}

impl<'c, 'b, 'p> Emitter<'c, 'b, 'p> {
    pub(super) fn table_unsupported(&self, what: &str, span: &Span) -> Diagnostic {
        self.unsupported(&format!("the table operation {what}"), span)
    }

    /// Evaluate one argument into either a table handle or a JSON value.
    fn table_arg(
        &mut self,
        a: &hir::Expr,
        blk: BlockRef<'c, 'b>,
        env: &mut Env<'c, 'b>,
        handles: &mut Vec<Value<'c, 'b>>,
        schemas: &mut Vec<(String, String)>,
    ) -> Result<(BlockRef<'c, 'b>, Option<serde_json::Value>), Diagnostic> {
        match &a.ty {
            Ty::Table(name) => {
                let text = self
                    .cx
                    .schema_text(name)
                    .map_err(|w| self.table_unsupported(&w, &a.span))?;
                schemas.push((text, name.clone()));
                let (cur, flow) = self.expr(a, blk, env)?;
                let Flow::Value(v) = flow else {
                    return Ok((cur, None));
                };
                handles.push(v[0]);
                Ok((cur, None))
            }
            Ty::Frame => {
                let (cur, flow) = self.expr(a, blk, env)?;
                let Flow::Value(v) = flow else {
                    return Ok((cur, None));
                };
                handles.push(v[0]);
                Ok((cur, None))
            }
            Ty::Prim(Prim::Str | Prim::Date | Prim::Timestamp) => {
                let ExprKind::Lit(Lit::Str(s)) = &a.kind else {
                    return Err(self.table_unsupported("with a dynamic Text argument", &a.span));
                };
                Ok((blk, Some(serde_json::Value::String(s.clone()))))
            }
            Ty::Prim(
                Prim::I8
                | Prim::I16
                | Prim::I32
                | Prim::I64
                | Prim::U8
                | Prim::U16
                | Prim::U32
                | Prim::U64,
            ) => {
                let ExprKind::Lit(Lit::Int(n)) = &a.kind else {
                    return Err(self.table_unsupported("with a dynamic Int argument", &a.span));
                };
                Ok((blk, Some(serde_json::Value::Number((*n).into()))))
            }
            Ty::Prim(Prim::F32 | Prim::F64) => {
                let ExprKind::Lit(Lit::Float(x)) = &a.kind else {
                    return Err(self.table_unsupported("with a dynamic Float argument", &a.span));
                };
                Ok((
                    blk,
                    serde_json::Number::from_f64(*x)
                        .map(serde_json::Value::Number)
                        .map(Some)
                        .unwrap_or(None),
                ))
            }
            Ty::Vec(elem) if matches!(&**elem, Ty::Prim(Prim::Str)) => {
                let ExprKind::Array(items) = &a.kind else {
                    return Err(
                        self.table_unsupported("with a dynamic List[Text] argument", &a.span)
                    );
                };
                let mut names = Vec::with_capacity(items.len());
                for item in items {
                    let ExprKind::Lit(Lit::Str(s)) = &item.kind else {
                        return Err(
                            self.table_unsupported("with a dynamic column name", &item.span)
                        );
                    };
                    names.push(serde_json::Value::String(s.clone()));
                }
                Ok((blk, Some(serde_json::Value::Array(names))))
            }
            Ty::Fn(_, _) | Ty::Unknown => {
                let ExprKind::Closure { params, body } = &a.kind else {
                    return Err(self.table_unsupported("a dynamic function argument", &a.span));
                };
                if params.len() != 1 {
                    return Err(self.table_unsupported(
                        "a closure with other than one row parameter",
                        &a.span,
                    ));
                }
                let ast = closure_expr(body, params[0].id).map_err(|(what, span)| {
                    self.table_unsupported(&format!("closure body with {what}"), &span)
                })?;
                Ok((
                    blk,
                    Some(serde_json::Value::String(format!("@tv_closure:{ast}"))),
                ))
            }
            other => Err(self.table_unsupported(&format!("arguments of type `{other}`"), &a.span)),
        }
    }

    /// Lower a `std.table::*` or `std.frame::*` call.
    pub(super) fn table_call(
        &mut self,
        path: &[String],
        e: &hir::Expr,
        args: &[hir::Expr],
        blk: BlockRef<'c, 'b>,
        env: &mut Env<'c, 'b>,
    ) -> Out<'c, 'b> {
        if !is_supported(path) {
            return Err(self.table_unsupported(&format!("`{}`", path.join("::")), &e.span));
        }
        let name = op_name(path);
        self.cx.state.need_table();
        let mut cur = blk;
        let mut handles: Vec<Value<'c, 'b>> = Vec::new();
        let mut schemas: Vec<(String, String)> = Vec::new();
        let mut jargs = Vec::new();
        for a in args {
            let (next, j) = self.table_arg(a, cur, env, &mut handles, &mut schemas)?;
            cur = next;
            if let Some(j) = j {
                jargs.push(j);
            }
        }
        // The result type is the declared row type; a `Frame` keeps the receiver's schema, which
        // `table_arg` has already added.
        let result = match &e.ty {
            Ty::Table(n) => {
                let text = self
                    .cx
                    .schema_text(n)
                    .map_err(|w| self.table_unsupported(&w, &e.span))?;
                schemas.push((text, n.clone()));
                (schemas.len() - 1).to_string()
            }
            Ty::Frame => "#frame".to_string(),
            Ty::Unit => "#unit".to_string(),
            Ty::Prim(p) if p.is_int() => "#int".to_string(),
            Ty::Prim(Prim::F64 | Prim::F32) => "#float".to_string(),
            Ty::Prim(_) => "#unit".to_string(),
            Ty::Option(_) => {
                return Err(self.table_unsupported(
                    "a nullable scalar result (return the value after checking `is_none`)",
                    &e.span,
                ));
            }
            other => {
                return Err(self.table_unsupported(&format!("a result of type `{other}`"), &e.span));
            }
        };

        let args_json = json_arg(&serde_json::Value::Array(jargs));
        let schemas_text = serde_json::json!(
            schemas
                .iter()
                .map(
                    |(j, _): &(String, String)| serde_json::from_str::<serde_json::Value>(j)
                        .unwrap()
                )
                .collect::<Vec<_>>()
        )
        .to_string();
        let op = self.str_const(cur, name);
        let aj = self.str_const(cur, &args_json);
        let sc = self.str_const(cur, &schemas_text);
        let rs = self.str_const(cur, &result);
        let h = handles
            .first()
            .copied()
            .unwrap_or_else(|| self.null_ptr(cur));
        let other = handles
            .get(1)
            .copied()
            .unwrap_or_else(|| self.null_ptr(cur));
        let call_args = [vec![h, other], op, aj, sc, rs].concat();
        let op_call = func::call(
            self.cx.ctx,
            FlatSymbolRefAttribute::new(self.cx.ctx, "tv_nt_call"),
            &call_args,
            &[self.cx.ptr()],
            self.loc,
        );
        let handle = self.push(cur, op_call);

        // A null return is a runtime error: print the ABI message and abort, as an unchecked table
        // operation in the interpreter would raise an error that stops the program.
        let zero = self.null_ptr(cur);
        let failed = self.push(
            cur,
            OperationBuilder::new("llvm.icmp", self.loc)
                .add_attributes(&[(
                    Identifier::new(self.cx.ctx, "predicate"),
                    IntegerAttribute::new(self.cx.i(64), 0).into(),
                )])
                .add_operands(&[handle, zero])
                .add_results(&[self.cx.i(1)])
                .build()
                .expect("valid pointer comparison"),
        );
        let ok_blk = self.new_block(&[]);
        let bad_blk = self.new_block(&[]);
        cur.append_operation(cf::cond_br(
            self.cx.ctx,
            failed,
            &bad_blk,
            &ok_blk,
            &[],
            &[],
            self.loc,
        ));
        self.report_native_error(bad_blk);
        self.tables.push(handle);
        match &e.ty {
            Ty::Unit => Ok((ok_blk, Flow::Value(vec![]))),
            Ty::Prim(
                Prim::I64
                | Prim::U64
                | Prim::I32
                | Prim::U32
                | Prim::I16
                | Prim::U16
                | Prim::I8
                | Prim::U8,
            ) => {
                let v = self.push(
                    ok_blk,
                    func::call(
                        self.cx.ctx,
                        FlatSymbolRefAttribute::new(self.cx.ctx, "tv_nt_i64"),
                        &[handle],
                        &[self.cx.i(64)],
                        self.loc,
                    ),
                );
                let ty = self.flat(&e.ty, &e.span)?[0];
                // `len` returns i64; narrower integer results are truncated below by callers.
                let _ = ty;
                Ok((ok_blk, Flow::Value(vec![v])))
            }
            Ty::Prim(Prim::F64) => {
                let v = self.push(
                    ok_blk,
                    func::call(
                        self.cx.ctx,
                        FlatSymbolRefAttribute::new(self.cx.ctx, "tv_nt_f64"),
                        &[handle],
                        &[Type::float64(self.cx.ctx)],
                        self.loc,
                    ),
                );
                Ok((ok_blk, Flow::Value(vec![v])))
            }
            Ty::Prim(Prim::F32) => {
                let v = self.push(
                    ok_blk,
                    func::call(
                        self.cx.ctx,
                        FlatSymbolRefAttribute::new(self.cx.ctx, "tv_nt_f64"),
                        &[handle],
                        &[Type::float64(self.cx.ctx)],
                        self.loc,
                    ),
                );
                let v = self.push(
                    ok_blk,
                    arith::truncf(v, Type::float32(self.cx.ctx), self.loc),
                );
                Ok((ok_blk, Flow::Value(vec![v])))
            }
            _ => Ok((ok_blk, Flow::Value(vec![handle]))),
        }
    }

    fn null_ptr(&self, blk: BlockRef<'c, 'b>) -> Value<'c, 'b> {
        self.push(blk, llvm::zero(self.cx.ptr(), self.loc))
    }

    fn report_native_error(&self, blk: BlockRef<'c, 'b>) {
        // A 512-byte stack buffer receives the message; `tv_nt_error` NUL-terminates it.
        let i64t = self.cx.i(64);
        let sz = self.int_const(blk, i64t, 512);
        let buf = self.call_libc_typed(blk, Libc::Malloc, &[sz], self.cx.ptr());
        let n = self.push(
            blk,
            func::call(
                self.cx.ctx,
                FlatSymbolRefAttribute::new(self.cx.ctx, "tv_nt_error"),
                &[buf, sz],
                &[i64t],
                self.loc,
            ),
        );
        let fd = self.int_const(blk, self.cx.i(32), 2);
        self.call_libc_typed(blk, Libc::Write, &[fd, buf, n], i64t);
        self.extern_call(blk, Libc::Abort.name(), &[], &[]);
        blk.append_operation(llvm::unreachable(self.loc));
    }
}
