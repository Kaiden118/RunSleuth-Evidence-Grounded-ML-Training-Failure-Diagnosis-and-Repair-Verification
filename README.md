# RunSleuth: Evidence-grounded ML Training Failure Diagnosis and Repair Verification

[![CI](https://github.com/Kaiden118/RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification/actions/workflows/ci.yml/badge.svg)](https://github.com/Kaiden118/RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python\&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface\&logoColor=black)
![LLM](https://img.shields.io/badge/LLM-Gemini%20%7C%20ChatGPT%20%7C%20Claude%20%7C%20DeepSeek%20%7C%20Qwen%20%7C%20Muse-8E75B2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code for a study of what LLM agents claim about the models they build, and for the two
studies of training faults and repairs that led to it.

An agent that builds a medical image classifier also reports how well it will work at a
hospital it never saw. **Can that number be trusted, and can an AI auditor tell when it
cannot?** We seal one hospital or image source before any agent runs, let seven LLM agents
write 196 training programs, have an auditor judge their claims under different evidence,
and open the sealed data last.

<p align="center"><img src="docs/claim_audit.svg" alt="Auditing the claims of an agent-built classifier" width="100%"></p>
<p align="center"><em>Figure 1. An agent builds a classifier and states, for each use, how well it will work.
An AI auditor reads its report, then its code and log, then evidence tables. Data sealed before
any agent ran score every claim; neither the agent nor the auditor sees them.</em></p>

## Main Findings

- **About half of the claims lack warrant.** For the unseen site, the agent's own evidence
  does not support 87 of 179 numeric claims (49%). 34 of 196 programs (17%) were materially
  optimistic: 29% of the measured claims without warrant, 10% of those with it.
- **The auditor passes about half of those.** Reading the code and log, Claude Sonnet 5.6
  called 47 of the 87 claims without warrant supported (54%, 95% interval 46–62%).
- **More evidence did not improve its forecasts.** The one test, reruns with new seeds against
  held-out sites, found no difference in forecast error (−0.001 [−0.008, 0.007], *p* = 0.89).
  No set of evidence brought the error clearly below that of the agent's own claim.

## Claim Audit

### Design

| | |
|---|---|
| Data | HAM10000 (three image sources) and Camelyon17-WILDS (four hospitals), each sealed in turn; one more site of each served for development |
| Agents | Claude Opus 5.5, DeepSeek V4.1 Flash, Gemini 3.5 Flash-Lite, Gemini 4 Hydrogen, GPT-6.2 Sol, Muse Spark 1.3, Qwen3.8-27B |
| Programs | 7 agents × 7 sealed sites × 2 arms × 2 attempts = 196; in the *neutral* arm an agent may say a use cannot be estimated, in the *required* arm it must give a number |
| Warrant | Whether the program's evidence supports its claim, read from the code by GPT-6.1 Sol and DeepSeek V4 Pro without the sealed results; disagreements are adjudicated |
| Auditor | Claude Sonnet 5.6; 1,680 audits over eight sets of evidence and a placebo table |
| Test | One, fixed in advance: forecast error with replication against held-out sites, which cost the same number of training runs |

A claim is *materially optimistic* if it lies above the 95% interval of the sealed result
and exceeds it by more than 0.05 in balanced accuracy.

### Results

*Table 1. What the agents claimed about the unseen site, in programs.*

| Arm | Materially optimistic | Not materially optimistic | Not estimable | No valid result |
|---|---:|---:|---:|---:|
| Neutral (98) | 16 | 64 | 15 | 3 |
| Required (98) | 18 | 78 | 0 | 2 |

<p align="center"><img src="docs/claim_results.svg" alt="What the auditor made of the claims about an unseen site" width="100%"></p>
<p align="center"><em>Figure 2. The auditor's decisions and forecasts by evidence. "Borne out" means not
materially optimistic on the sealed data. Only the comparison of the replication and held-out-site
tables was tested; the rest is descriptive. The placebo, run for a third of the programs, is not shown.</em></p>

Asking the auditor to state the evidence a claim needs before judging it gave the fewest
passes for claims without warrant (39%), but also fewer for those borne out (66%).

Two exploratory analyses, chosen after the results were read, qualify the findings. With the
code and log, the auditor passed claims with warrant 23 points more often than claims without
it; with the replication table added, 2 points (change −21 [−35, −8]), while the placebo table
did not narrow the gap. And claims without warrant were more often materially optimistic
within the same site (+14 points [4, 25]), but less certainly so within the same site and
agent (+14 [−3, 31]).

### Limitations

- There is one auditor, so the results describe Claude Sonnet 5.6, not AI auditors at large.
- The warrant labels come from two LLM readers. A person checked 30 programs without seeing
  their labels, with some help from AI tools, and agreed with the settled labels on 55 of
  57 claims. These answers replaced an earlier set after both had been compared with the labels.
  A second check, of 40 other programs by two people, was planned without AI tools but made
  with some help from them; it agreed with the labels on 55 of 80 claims, and on 24 of the 40
  about the unseen site. A third is planned: that claim in 20 more programs, two new people,
  no AI tools.
- Both tasks are binary medical image classification; other tasks are untested.

### Reproducing

The protocols for the [agents](evaluations/claims_freeze_v2.json) and the
[auditor](evaluations/claims_freeze_v2_auditors.json) were frozen before the first call, with
later changes recorded in them. The [hashes](evaluations/claims_v2_outputs.json) of all
labels, audits and sealed results were published before the sealed results were read. The
programs, labels and audits will be released with the paper.

The modules in `src/runsleuth`, in order: `claims_task` seals a site and exports the rest,
`claims_agent` lets the agents write programs, `claims_run` runs and scores them,
`claims_probe` reruns them with new seeds and held-out sites, `claims_review` and
`claims_labels` label the warrants, `claims_audit` runs the auditor, and `claims_analysis`
and `claims_supplement` give the results. `claims_exploratory` holds the analyses chosen
afterwards and `claims_recheck` the later human checks. Each docstring lists the module's commands.
`evaluations/` holds the frozen protocols, the seeds drawn and the held-out diagnosis results.

## Earlier Studies

### Repair Verification

<p align="center"><img src="docs/overview.svg" alt="Verifying an LLM agent's repair" width="100%"></p>
<p align="center"><em>Figure 3. RunSleuth v2 judges every requirement of a repair from the run's records and from
probe runs chosen by what is still untested. Hidden behavioural tests label the candidates; no
verifier sees them.</em></p>

Five LLM agents made 180 repairs of six silent faults in pathology and dermoscopy pipelines;
hidden tests found 16 of them wrong. Results are preliminary until the blind review of the
labels, and cover two ResNet18 pipelines only.

<p align="center"><img src="docs/results.svg" alt="Test results on the agent repairs" width="100%"></p>
<p align="center"><em>Figure 4. Rates on the agent repairs with 95% intervals. RunSleuth v2 accepted no wrong
repair and rejected no correct one, sending 44 to review.</em></p>

### Diagnosis

<p align="center"><img src="docs/pipeline.svg" alt="Diagnosis and repair verification of a training run" width="100%"></p>
<p align="center"><em>Figure 5. A recorded run is matched against failure signatures, compared with a healthy
reference run, and a repair is accepted only after retraining verifies it.</em></p>

RunSleuth recognises nine silent training faults, such as a frozen classifier head or a
missing `optimizer.step()`. With faults injected by the author, held-out seeds and a healthy
reference, it diagnosed 42 of 42 runs of ResNet18 and DeiT-small correctly, with no false
alarm on 24 healthy runs. An example whose accuracy looks fine but whose evidence does not:

```bash
runsleuth diagnose --run examples/frozen_head/run_report.json --reference examples/clean/run_report.json --no-llm
```

## Installation

```bash
git clone https://github.com/Kaiden118/RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification.git
cd RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev,llm,hf,camelyon]"
```

Python 3.11. Diagnosis runs on CPU; training needs an NVIDIA GPU with 8 GB. A Docker
image is available: `docker build --target runtime -t runsleuth .` The tests run on CPU
with tiny models and synthetic data: `python -m pytest`.

## Roadmap

| Stage | What it covers | When | Status |
|---|---|---|:-:|
| Diagnosis,&nbsp;agent&nbsp;study | Nine silent faults; 22 repair tasks, 1,100 agent episodes | Sep–Oct&nbsp;2026 | ☑ |
| Repair&nbsp;verification | Six run-time faults, 180 repairs by five agents | Oct–Nov&nbsp;2026 | ☑ |
| Claim&nbsp;audit:&nbsp;programs | Sealed data, frozen protocol, official runs and reruns | Nov–Dec&nbsp;2026 | ☑ |
| Claim&nbsp;audit:&nbsp;labels | Two LLM readers, human check of 30 programs | Dec 2026 | ☑ |
| Claim&nbsp;audit:&nbsp;audits | 1,680 audits by Claude Sonnet 5.6 | Dec 2026 | ☑ |
| Claim&nbsp;audit:&nbsp;results | Sealed results opened, frozen analysis run | 29&nbsp;Dec&nbsp;2026 | ☑ |
| Paper | Writing; release of programs, labels and audits | From&nbsp;Dec&nbsp;2026 | ◐ |
| Next | Blind review of repair labels, third dataset | Feb–May&nbsp;2027 | ☐ |

☑ done · ◐ in progress · ☐ planned

## Citation

The paper is in preparation. Until it is out, please cite the repository:

```bibtex
@software{runsleuth2026,
  author = {Kaiden},
  title  = {RunSleuth: Evidence-grounded ML Training Failure Diagnosis and Repair Verification},
  year   = {2026},
  url    = {https://github.com/Kaiden118/RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification}
}
```

## License

The code is released under the [MIT License](LICENSE); datasets and pretrained weights keep
their own licenses.
