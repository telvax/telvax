# SQL UDFs nativas (`tvx_*`)

Registradas no `SessionContext` do DataFusion por `runtime/src/sql_udf.rs` e disponíveis em
qualquer `t.sql("...")` sem ponte Python↔JVM. Substituem as UDFs Python dos ETLs Spark
(`pipelines de referência).

| UDF | Assinatura | Equivalente Python/Spark | Origem |
|---|---|---|---|
| `tvx_iso_duration` | `(Text) -> Int?` | `int(aniso8601.parse_duration(s).total_seconds())` | `pipeline de referência` |
| `tvx_nfd` | `(Text) -> Text?` | `unicodedata.normalize("NFD", s)` | `pipelines de referência|
| `tvx_strip_accents` | `(Text) -> Text?` | NFD sem combining marks | `pipelines de referência|
| `tvx_levenshtein` | `(Text, Text) -> Int?` | `distance(a, b)` | `pipeline de referência` |
| `tvx_json_text` | `(Text, Text) -> Text?` | `json.loads(v)[key]` | `pipeline de referência` |
| `tvx_json_path` | `(Text, Text) -> Text?` | caminho pontuado `a.b.c`, índices de array | `pipelines de referência|
| `tvx_json_is_object` | `(Text) -> Int?` | `isinstance(json.loads(v), dict)` (1/0) | `pipeline de referência` |
| `tvx_nfd_strip_marks` | `(Text) -> Text?` | NFD + remoção de `combining class != 0` (equivalente exato a `unicodedata.combining`, preserva variation selectors ccc=0) | `pipelines de referência|
| `tvx_regex_replace` | `(Text, Text, Text) -> Text?` | `regexp_replace` com `\p{M}`, `\p{P}`, `\p{Sm}`, `\p{ASCII}` e capturas `$1`/`\1` (fancy-regex) | `pipelines de referência|
| `tvx_stopwords_remove` | `(Text, Text) -> Text?` | `regexp_replace` com alternância `\b(palavra1|palavra2)\b` a partir de lista CSV | `pipelines de referência|
| `tvx_udf_perfis` | `(Text, Text) -> Text?` | `dict_perfis.get(id_page_profile_owner)` com o DE/PARA passado como objeto JSON em vez de `rdd.collectAsMap()` | `pipelines de referência|

Todas retornam `NULL` quando qualquer argumento é `NULL` ou malformado, preservando o
comportamento das UDFs Python. Exemplo:

```telvax ignore
t = read_csv("comments.csv")
terms = t.sql("""
    SELECT tvx_stopwords_remove(
             tvx_regex_replace(tvx_nfd(ds_comment), '\\p{M}', ''),
             'o,a,de,do,da,em,com,para,que,e'
           ) AS ds_terms,
           tvx_udf_perfis(id_page_profile_owner, de_para_json) AS ds_profile_presentation
    FROM t
""")
```

Resultados medidos (paridade canônica + processo completo, 1 warm-up + mediana de 7):
`pipeline de referência (relatório de vídeos)` 188,87× (10k) / 8,50× (1M) vs PySpark 4.3;
`pipeline de referência (categorias)` 709,43× (2.000 JSONs reais, SHA-256 idêntico).

## Janelas SQL e colunas aninhadas (#704)

`std.table.sql` usa o DataFusion 55 e aceita diretamente `LAG(...) OVER (PARTITION BY ... ORDER BY ...)`,
`ROW_NUMBER() OVER (...)`, `WITH`, `string_agg(... ORDER BY ...)` e `array_agg(named_struct(...))`
sem ponte Python↔JVM. Colunas `List[T]` são suportadas em `Table[Row]`; `std.table.explode` e
`std.table.explode_outer` expandem uma linha por elemento da lista, repetindo as demais colunas
(`explode` descarta listas vazias/nulas; `explode_outer` preserva a linha com `None`).
