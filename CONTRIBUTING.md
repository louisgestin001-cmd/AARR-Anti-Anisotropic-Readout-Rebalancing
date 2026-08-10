# Contributing

The highest-value contribution is **independent replication**. Please report:

- exact checkpoint + revision;
- whether embeddings are tied;
- embedding key and final normalization key;
- AARR mode, beta, quantile, scale, and RMS-preservation setting;
- a pre-registered/frozen evaluation split;
- baseline and edited NLL/perplexity, ranking metrics, and generation regressions;
- negative results.

Do not tune beta/quantile on the test split and then report that split as held out.
