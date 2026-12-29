# SQL UDFs nativas (`tvx_*`)

Registradas no `SessionContext` do DataFusion por `runtime/src/sql_udf.rs` e disponíveis em
qualquer `t.sql("...")` sem ponte Python↔JVM. Substituem as UDFs Python dos ETLs Spark
(`co001`, `co023`, `co025`, `co026`, `co027`, `co036`, `co041`, `co050`).

| UDF | Assinatura | Equivalente Python/Spark | Origem |
|---|---|---|---|
| `tvx_iso_duration` | `(Text) -> Int?` | `int(aniso8601.parse_duration(s).total_seconds())` | `co001/transform-videos-report.py` |
| `tvx_nfd` | `(Text) -> Text?` | `unicodedata.normalize("NFD", s)` | `co023`, `co025`, `co041` |
| `tvx_strip_accents` | `(Text) -> Text?` | NFD sem combining marks | `co025`, `co041/annotate.py` |
| `tvx_levenshtein` | `(Text, Text) -> Int?` | `distance(a, b)` | `co041/annotate.py` |
| `tvx_json_text` | `(Text, Text) -> Text?` | `json.loads(v)[key]` | `co036/load_categories.py` |
| `tvx_json_path` | `(Text, Text) -> Text?` | caminho pontuado `a.b.c`, índices de array | `co036`, `co050` |
| `tvx_json_is_object` | `(Text) -> Int?` | `isinstance(json.loads(v), dict)` (1/0) | `co036/load_categories.py` |
| `tvx_nfd_strip_marks` | `(Text) -> Text?` | NFD + remoção de `combining class != 0` (equivalente exato a `unicodedata.combining`, preserva variation selectors ccc=0) | `co023/get_stopwords`, `co025` |
| `tvx_regex_replace` | `(Text, Text, Text) -> Text?` | `regexp_replace` com `\p{M}`, `\p{P}`, `\p{Sm}`, `\p{ASCII}` e capturas `$1`/`\1` (fancy-regex) | `co023/transform-sdh-comments.py`, `co025`, `co041` |
| `tvx_stopwords_remove` | `(Text, Text) -> Text?` | `regexp_replace` com alternância `\b(palavra1|palavra2)\b` a partir de lista CSV | `co023/get_stopwords`, `co025` |
| `tvx_udf_perfis` | `(Text, Text) -> Text?` | `dict_perfis.get(id_page_profile_owner)` com o DE/PARA passado como objeto JSON em vez de `rdd.collectAsMap()` | `co025`, `co026`, `co027` |

Todas retornam `NULL` quando qualquer argumento é `NULL` ou malformado, preservando o
comportamento das UDFs Python. Exemplo:

```telvax
t: Table[Row] = read_csv("comments.csv")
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
`co001/transform-videos-report.py` 188,87× (10k) / 8,50× (1M) vs PySpark 4.3;
`co036/load_categories.py` 709,43× (2.000 JSONs reais, SHA-256 idêntico).
