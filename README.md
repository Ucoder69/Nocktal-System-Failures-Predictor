# Prediction of System Failures

## Problem Statement

Machines and industrial infrastructure often exhibit warning signs before experiencing unexpected failures. However, identifying these patterns in advance remains challenging, leading to costly downtime, maintenance expenses, and operational disruptions.

---

## Our Solution

We built an end-to-end pipeline that watches GPU telemetry and answers two questions:

1. **Will this GPU node fail soon?** (early warning, within the next 1, 6 or 24 hours)
2. **How much useful life is left?** (RUL, measured as hours until the next failure)

GPUs are a good test case: they run hot, fail expensively, and leave a rich sensor trail
(temperature, power, error codes) before they go down.

## Scope: Why GPUs(in Data Centres)?

Failure prediction applies to almost any machine, so we deliberately narrowed our scope to
GPUs and other components found in data centers, for three reasons.

1. **High cost of failure.** GPUs are among the most expensive components in a data center.
   One failing GPU can crash a long training job, stall inference services, break service
   guarantees (SLAs) and leave costly hardware idle until it is replaced.
2. **Rich, labeled data exists.** Data-center GPUs are monitored continuously
   (temperature, power, error codes), and real telemetry with failure labels is publicly
   available. Most industrial machines have no open failure data of this quality.
3. **A focused sprint.** A single, well-defined component class lets us do one thing
   properly (labels, features, fair model comparison) within the hackathon timeline,
   instead of spreading thinly across machine types.

The method (sensor windows -> failure risk -> remaining useful life) is not GPU-specific.
We discuss extending it to other data-center components in Future Work.

---

## Dataset Information

---
## AI/ML Approach

---
