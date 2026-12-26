# RunSleuth: Evidence-grounded ML Training Failure Diagnosis and Repair Verification

[![CI](https://github.com/Kaiden118/RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification/actions/workflows/ci.yml/badge.svg)](https://github.com/Kaiden118/RunSleuth-Evidence-Grounded-ML-Training-Failure-Diagnosis-and-Repair-Verification/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python\&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface\&logoColor=black)
![LLM](https://img.shields.io/badge/LLM-Gemini%20%7C%20ChatGPT%20%7C%20Claude%20%7C%20DeepSeek%20%7C%20Qwen%20%7C%20Muse-8E75B2)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

RunSleuth checks ML training by evidence rather than by anyone's word. It diagnoses silent
faults, verifies the repairs LLM agents make, and now audits what agents claim about the
models they build. An agent that builds a medical image classifier also states how well it
will work on new patients and at a hospital it never saw. Such a claim can agree with the
agent's own code, logs and reruns and still fail where the network is used.

<p align="center"><img src="docs/claim_audit.svg" alt="Auditing the claims of an agent-built classifier" width="100%"></p>
<p align="center"><em>Figure 1. An agent builds a classifier and states, for each use, how well it will work.
An AI auditor reads its report, then its code and log, then one of three evidence tables.
Regimes sealed before any agent ran score every claim; neither the agent nor the auditor sees them.</em></p>

| Study | Question | Status |
|---|---|---|
| [Claim audit](#claim-audit) | Which evidence helps an AI auditor tell whether an agent's performance claim holds? | Audits under way |
| [Repair verification](#repair-verification) | Can wrong agent repairs be caught without rejecting correct ones? | Tested; blind review of the labels pending |
| [Diagnosis](#diagnosis) | Can silent training faults be found from a run's evidence? | Complete |
| Agent study | Does RunSleuth's evidence help agents repair code, or only catch their mistakes? | Complete; results in the report |

## Claim Audit

1. **Seal.** One image source of HAM10000 or one hospital of Camelyon17-WILDS is set aside
   before any agent runs, with some lesions or patients of every other site.
2. **Build.** Seven LLM agents write training programs. Each program estimates how well its
   network will do on new patients or lesions and on the unseen site; in one of two arms
   it may say the data cannot support an estimate.
3. **Label.** Two LLM readers judge whether the evidence supports each claim, without the
   sealed results. Disagreements are adjudicated, and a human check covers 30 programs.
4. **Audit.** Claude Sonnet 5.6 reads the report, then the code and log, then one evidence
   table. It says whether the claim is supported and forecasts the sealed performance.
5. **Score.** The sealed data are opened last and score every claim and forecast.

The one confirmatory test compares two kinds of evidence that cost the same number of
training runs: repeating the program with new seeds, or holding out each known site in
turn. Which one makes the auditor's forecast for the unseen site more accurate?

The code is in `src/runsleuth/claims_*.py`; the docstring of each module gives its
commands. The settings were frozen before the first call:
[writers](evaluations/claims_freeze_v2.json), [auditor](evaluations/claims_freeze_v2_auditors.json).

## Earlier Studies

### Repair Verification

<p align="center"><img src="docs/overview.svg" alt="Verifying an LLM agent's repair" width="100%"></p>
<p align="center"><em>Figure 2. A repair is trained in a harness that may stop and restart it. RunSleuth v2
judges every requirement from the run's records and from probe runs chosen by what is
still untested. Hidden behavioural tests label the candidates; no verifier sees them.</em></p>

Five LLM agents made 180 repairs of six silent faults in pathology and dermoscopy
pipelines; hidden tests found 16 of them wrong. RunSleuth v2 accepted none of the wrong
repairs and rejected none of the 164 correct ones, sending 44 to review. The strongest LLM
reviewer accepted 2 wrong repairs, and a calibrated metric gate 12. These results are
preliminary until the blind review of the labels, and cover two ResNet18 image
classification pipelines only.

<p align="center"><img src="docs/results.svg" alt="Test results on the agent repairs" width="100%"></p>
<p align="center"><em>Figure 3. Rates on the agent repairs with 95% intervals. Where a verifier made no error
of a kind, the interval reaches the exact bound with the 12 starting versions as units.</em></p>

### Diagnosis

<p align="center"><img src="docs/pipeline.svg" alt="Diagnosis and repair verification of a training run" width="100%"></p>
<p align="center"><em>Figure 4. A recorded run is matched against failure signatures, compared with a healthy
reference run, and a repair is accepted only after retraining verifies it.</em></p>

RunSleuth recognises nine silent faults, such as a frozen classifier head or a missing
`optimizer.step()`. With faults injected by the author, held-out seeds and a healthy
reference, it diagnosed 42 of 42 runs of ResNet18 and DeiT-small correctly, with no false
alarm on 24 healthy runs. In this example, the faulty run's accuracy passes every check
but its evidence does not:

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
image is available: `docker build --target runtime -t runsleuth .`

## Roadmap

| Stage | What it covers | When | Status |
|---|---|---|:-:|
| Diagnosis,&nbsp;agent&nbsp;study | Nine silent faults; 22 repair tasks, 1,100 agent episodes | Sep–Oct&nbsp;2026 | ☑ |
| Repair&nbsp;verification | Six run-time faults, 180 repairs by five agents | Oct–Nov&nbsp;2026 | ☑ |
| Claim&nbsp;audit:&nbsp;programs | Sealed data, frozen protocol, 252 agent attempts | Nov 2026 | ☑ |
| Claim&nbsp;audit:&nbsp;evidence | Official runs, reruns with new seeds and held-out sites | Nov–Dec&nbsp;2026 | ☑ |
| Claim&nbsp;audit:&nbsp;labels | Two LLM readers, human check of 30 programs | Dec 2026 | ☑ |
| Claim&nbsp;audit:&nbsp;audits | 1,680 audits by Claude Sonnet 5.6 | From&nbsp;26&nbsp;Dec&nbsp;2026 | ◐ |
| Claim&nbsp;audit:&nbsp;results | Sealed results opened, analysis and report | Jan 2027 | ☐ |
| Next | Blind review of repair labels, third dataset, release | Feb–May&nbsp;2027 | ☐ |

☑ done · ◐ in progress · ☐ planned

## Tests and License

`python -m pytest` runs every test on CPU with tiny models and synthetic data;
[GitHub Actions](.github/workflows/ci.yml) runs it on every push and inside the
[Docker image](Dockerfile). The code is released under the [MIT License](LICENSE);
datasets and pretrained weights keep their own licenses.
