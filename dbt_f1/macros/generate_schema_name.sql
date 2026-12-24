{#
  Use custom schema names verbatim instead of dbt's default
  "<target_schema>_<custom_schema>" prefixing.

  Without this, models configured with +schema: staging / +schema: main land in
  "main_staging" / "main_main" (target schema "main" + custom suffix). That breaks
  unqualified queries like `SELECT * FROM f1_race_features` in pipelines/flows.py.
  With this macro they land in "staging" and "main" as intended — and "main" is
  DuckDB's default search schema, so the mart is reachable without qualification.
#}
{% macro generate_schema_name(custom_schema_name, node) -%}
    {%- if custom_schema_name is none -%}
        {{ target.schema }}
    {%- else -%}
        {{ custom_schema_name | trim }}
    {%- endif -%}
{%- endmacro %}
