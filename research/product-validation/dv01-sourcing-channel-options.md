# DV-01 sourcing-channel options

- **Status:** Researched options only; not a candidate roster or recruitment lock
- **Research snapshot:** 2026-07-18
- **Governing protocol:**
  [`../../decisions/dv01-incident-interview-protocol.md`](../../decisions/dv01-incident-interview-protocol.md)
- **Product value:** `UNVALIDATED`

## Current boundary

No individual candidate was identified or contacted while preparing this document. No moderator,
community, organization, or candidate may be contacted from this research alone.

Candidate identification and candidate outreach are separate gates:

1. **Before private candidate identification,** the architect must approve a role-only
   identification procedure. It must freeze the allowed source surfaces and role-evidence fields,
   source cutoff, candidate-universe construction, selector, ordering and tie-break rules,
   alternate count, selector-knowledge declarations, private storage, and prohibition on external
   contact.
2. **After the private roster exists but before outreach,** the architect must ratify every item
   under `Human approvals required before outreach` in the governing protocol, freeze the complete
   trial and recruitment locks, and verify the independent witness or approved public timestamp.
3. **Only after the full lock and witness** may humans contact candidates in the frozen order.

This document grants none of those approvals. It also creates no moderator-contact exception. If a
channel requires moderator permission, use it only after a separately ratified protocol amendment
defines that stage, its frozen recipients and message, allowed response fields, data handling, and
prohibition on candidate nomination. Otherwise exclude that channel using its published rules.

The recommended method is to recruit by current job responsibility from several official
communities. Do not select someone because they wrote a relevant issue, fixed a known bug, spoke at
a conference, or appears likely to support InferSpec.

## Who the study needs

The protocol's segment totals remain unchanged:

| Segment | Completed interviews | Responsibility to screen for |
|---|---:|---|
| Runtime or backend maintainer | 5 | Owns an inference runtime, compiler, kernel, backend, or runtime release |
| Self-hosted inference or platform engineer | 5 | Owns deployment, qualification, rollback, serving, or production operations |
| Conversion, publishing, or quantization engineer | 3 | Owns model export, conversion, quantization, publication, or artifact validation |
| Serving-isolation or security engineer | 2 | Owns tenant, request, cache, state, cancellation, credential, or serving boundaries |
| **Total** | **15** | |

Titles are search hints, not proof of eligibility:

- **Runtime/backend:** inference runtime engineer, ML systems engineer, compiler engineer,
  accelerator backend engineer, kernel engineer, runtime maintainer, runtime release engineer.
- **Platform:** ML platform engineer, inference platform engineer, AI infrastructure engineer,
  production ML engineer, MLOps engineer, GPU platform engineer, ML serving SRE.
- **Conversion:** model optimization engineer, quantization engineer, model conversion engineer,
  model publishing engineer, ONNX engineer, inference optimization engineer.
- **Serving/security:** ML platform security engineer, AI infrastructure security engineer,
  multi-tenant serving engineer, GPU isolation engineer, or a cloud security engineer personally
  responsible for inference infrastructure.

Generic application security, prompt security, AI policy, model usage, or hobby activity is not
enough. Role qualification must be completed before any incident question.

## Illustrative channel-allocation candidate

This allocation is a draft input for human review. It is not a frozen recruitment plan. None of its
channels, slots, or ordering may be copied into a trial lock without separate architect
ratification under the governing protocol.

| Option | Segment and slots | Official public channel | Why it may fit | Main selection risk |
|---|---|---|---|---|
| A | Runtime/backend: 2 | [vLLM developer Slack](https://slack.vllm.ai/) | Runtime, backend, kernel, and release contributors coordinate development there | vLLM and highly active-contributor bias |
| B | Platform: 2 | [KServe CNCF Slack and community meetings](https://kserve.github.io/website/docs/next/community/get-involved) | Production model serving, Kubernetes data plane, deployment, and operations | Kubernetes-heavy sample |
| C | Platform: 1 | [vLLM user forum](https://discuss.vllm.ai/) | Self-hosted serving users discuss models, hardware, deployment, and operations | Combined vLLM-branded sourcing reaches three slots |
| D | Platform: 1 | [MLOps Community](https://mlops.community/) | Broad production ML and platform practitioner pool | Learner, consultant, and vendor participation requires strict screening |
| E | Platform: 1 | [NVIDIA Triton GitHub Discussions](https://github.com/triton-inference-server/server/discussions) | Production multi-framework serving, batching, backends, and deployment | NVIDIA and GPU concentration |
| F | Runtime/backend: 1 | [PyTorch developer forum](https://dev-discuss.pytorch.org/) | Core runtime, compiler, backend, testing, deployment, and release work | PyTorch and large-organization bias |
| G | Runtime/backend: 1 | [llama.cpp GitHub Discussions](https://github.com/ggml-org/llama.cpp/discussions) | Backend, hardware, execution, optimization, and server work | Edge and hobbyist population requires role screening |
| H | Runtime/backend: 1 | [Apache TVM community](https://tvm.apache.org/community) | Compiler, runtime, code generation, and accelerator backend work | More compiler and research focused than serving focused |
| I | Conversion: 1 | [ONNX community, Slack, and SIGs](https://onnx.ai/) | Framework-to-runtime interoperability, export, conversion, and optimization | Standards and ONNX ecosystem bias |
| J | Conversion: 1 | [Hugging Face Discord](https://hf.co/join/discord) and [forum](https://discuss.huggingface.co/) | Model publishing, Transformers, Optimum, GGUF, ONNX, and quantization | Large hobbyist and self-promotion population |
| K | Conversion: 1 | [PyTorch Forums](https://discuss.pytorch.org/) | Quantization, export, conversion, and deployment categories | Support-question and PyTorch-only bias |
| L | Serving/security: 1 | [OpenSSF AI/ML Security Working Group](https://openssf.org/groups/ai-ml-security/) | Open AI/ML security group covering development through deployment | Much work is supply chain or prompt security, not serving isolation |
| M | Serving/security: 1 | [CNCF TAG Security](https://tag-security.cncf.io/contributing/) | Open cloud-native security community with Slack and meetings | Most members will not personally own inference boundaries |

Allocation totals:

- runtime/backend: 5;
- self-hosted/platform: 5;
- conversion/publishing/quantization: 3;
- serving-isolation/security: 2;
- overall: 15.

No proposed channel receives more than two slots, and three slots are sourced through
vLLM-branded channels. Actual engine, project, and organization concentration remains unknown until
the private roster is cluster-normalized. Someone found through KServe, MLOps Community, Triton, or
a security group may still work primarily on vLLM or for the same organization. Enforce the limits
of four completed participants centered on one engine or project and two completed participants
per organization using roster evidence, not channel origin.

## Recommended sourcing order after approval

### 1. Ratify a private identification procedure

Before any person is identified, freeze:

- the exact public source surfaces and discovery cutoff;
- allowed role-only evidence fields and prohibited incident fields;
- how the complete candidate universe is constructed within each channel and segment;
- the selector identity and what prior knowledge the selector must declare;
- a deterministic or independently witnessed ordering and tie-break method;
- the number and construction of alternates;
- the private storage and access rules;
- a prohibition on external messages, bulk member-list scraping, and candidate nomination.

Record why every entry is admitted to the candidate universe. Do not choose familiar, prominent,
responsive-looking, or apparently sympathetic people.

### 2. Build the private candidate and alternate roster

Only after that narrow authorization may a human identify candidates using current responsibility
and the frozen source fields. This is preliminary sourcing evidence, not final role qualification.
Do not inspect incident threads to choose people. Freeze the ordered primary and alternate list
before learning incident history.

A threshold primary may use selector knowledge `none` or `role_only`. A known public-issue author
may enter only through the capped `known_public_incident` category, with the author flag and
selector declaration agreeing. `known_private_incident` and `unknown` are not eligible for a
threshold primary. Record the selector-knowledge declaration before roster locking.

Enforce:

- no more than two completed participants from one organization;
- no more than four completed participants centered on one engine or project;
- no more than three completed participants known to be public issue authors;
- replacement only by the next frozen alternate in the same segment and channel;
- the ratified contact-attempt and elapsed-time rules.

### 3. Normalize clusters, then ratify and witness the complete trial

Cluster-normalize the private roster using actual organization and engine or project
responsibility. Channel origin is not a substitute. If the frozen universe cannot satisfy a cap,
return for review rather than silently substituting a person or channel.

Ratify the consent, recording, storage, access, retention, deletion, roles, classifiers, resolver,
messages, channels, roster, alternates, cadence, role rubric, controlled vocabularies, event policy,
early-stop triggers, transfer mechanism, legal review, and all other human-owned protocol inputs.
Generate and validate the trial and recruitment locks. Independently verify the required witness
signature or approved public timestamp.

### 4. Contact in frozen order

Only then may humans contact candidates. Determine role eligibility before incident questions.
Complete the solution-blind problem interview before showing or describing InferSpec. Aggregate
only under the governing completion or early-stop rule.

Roster-stage role evidence does not establish final qualification. The frozen assessor must decide
eligibility from question 1 alone and create the timestamped role-decision artifact before any
incident question.

If a selected channel requires prior moderator permission, do not contact its moderator under this
options document. Either exclude the channel using published rules or first ratify a governing
protocol amendment for a narrow permission stage. A moderator may not nominate candidates or
change roster order.

## Backup sources

Use these only through a reviewed new allocation, never as silent replacements:

- [MLSys](https://mlsys.org/) for runtimes, serving, compilers, testing, privacy, and security;
- [ONNX community news and meetups](https://onnx.ai/news.html) for conversion and interoperability;
- [Cloud Native AI and Inference Day](https://events.linuxfoundation.org/kubecon-cloudnativecon-north-america/co-located-events/cloud-native-ai-inference-day/)
  for platform and serving roles through an organizer-approved neutral notice.

Do not scrape speaker, sponsor, attendee, issue-author, or contributor lists. A conference or
project affiliation does not establish role eligibility.

## Main risks to report

- Open-source communities underrepresent private enterprise teams.
- English-language Slack, Discord, and forums introduce geography, language, and timezone bias.
- Vendor communities may create ecosystem loyalty or commercial conflicts.
- Conference channels favor speakers, sponsors, researchers, and people able to travel.
- Broad MLOps and security communities will require more role-screened alternates.
- Public project channels make incident-first selection tempting.
- Several candidates may unknowingly cluster within one employer, customer, or project.

Report these limitations with the final denominator. Do not claim that the sample represents all AI
teams or all inference users.

## Recommendation

For architect review, the strongest channel options for the runner side are KServe, MLOps
Community, Triton, and the vLLM user forum. Maintainer-side options are vLLM, PyTorch developer
discussions, llama.cpp, and TVM. Conversion options are ONNX, Hugging Face, and PyTorch Forums.
OpenSSF and CNCF TAG Security are possible sources for the two narrowly screened serving-security
slots. None of these channels, quotas, or ordering may be copied into a trial lock without the
separate identification-method approval and complete later trial ratification described above.

Avoid LinkedIn cold outreach, issue-author targeting, conference-attendee scraping, generic AI
groups, paid lead lists, and any message sent before the governing locks permit it.
