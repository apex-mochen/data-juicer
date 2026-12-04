# combined_logical_filter

Combine keep predicates across filters. With `logical_op: and`, every child
must keep the row. With `logical_op: or`, any child can keep the row.

```yaml
process:
  - combined_logical_filter:
      filter_ops:
        - text_length_filter:
            text_key: title
            min_len: 70
        - text_length_filter:
            text_key: text
            min_len: 750
      logical_op: and
```

In this example the two length filters can use the same statistic name because
each computes on a separate copy of the incoming statistics. Each child gets
the same input row and metadata. The combined operator preserves the incoming
statistics and adds `combined_logical_filter_keep` for the final decision.

Put all filters inside `filter_ops`. Each list entry names one filter and its
configuration. Child predicates run on the original batch. Composing with `and`
can evaluate more rows in later predicates than a sequential recipe that drops
rows after each filter.

组合算子把同一条样本交给各个子算子。`and` 要求所有子算子都保留该样本，
`or` 要求至少一个子算子保留。子算子各自计算统计量，并把最终保留结果记录在
`combined_logical_filter_keep`。
