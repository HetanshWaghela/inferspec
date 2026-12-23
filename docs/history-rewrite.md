# History rewrite of 2026-12-23

Before this repository was made public, its git history was rewritten once, on 2026-12-23. This
note says what changed and gives the table needed to translate an old commit ID into the new one.

## What changed

- Excerpts of private correspondence, and a path to a private local notes file, were removed from
  earlier revisions of `plan.md`. One related line in a risk table and one phrase in a paragraph
  about checks were reworded.
- Absolute paths from a local machine were replaced with neutral placeholders (`<repository root>`
  and `<os-temp-dir>`). They appeared in `decisions/gate-a-item-1-evidence.md` and
  `decisions/candle-stock-spike-evidence.md`.
- A maintainer-only prompt template file was removed from every revision. The message of the one
  commit that introduced it, "WP-00", was shortened to match.

## What did not change

The code, the specification, the decision and evidence records, the commit order, every author and
every date are the same as before, apart from the items above. Commit messages are unchanged except
for the "WP-00" commit mentioned above and one message in which a commit ID was translated to the
new ID.

The 40 oldest commits, up to "A3-CANDLE-01: add isolated stock Candle proof adapter",
kept their IDs because nothing in them was touched. Every later commit has a new ID, because a git
commit ID depends on the IDs of its parents.

## Why the table matters

The decision and evidence records cite commits by ID, for example "implementation revision" or
"baseline commit". In the current files those citations were updated to the new IDs in the commit
that added this note. Older revisions of the same files, which are still in the history, keep the
IDs that were current when they were written. The table maps any old ID, in its full or abbreviated
form, to the commit that replaced it. To translate a citation, search this page for the old ID. The
old column always holds the full 40 characters, so an abbreviated ID matches as a prefix.

## Rewritten commits

104 commits, oldest first. Subjects are shown for orientation only.

| Old ID | New ID | Subject |
|---|---|---|
| `47fb86af1488a3352be47cb8422c2be1e7074825` | `6958a1e6af4ae91ea2e600f59101b398260b0e21` | A3-CANDLE-01: record stock spike evidence |
| `969dee8482c1f7edf71cfb594878c7111d2d7d86` | `b630c2d984e2e91410d57e110605960f1bb703eb` | A3-LLAMA-01: freeze llama.cpp spike contract |
| `c56e9026dc127963690228053b48bb80cdb6cfab` | `781f008a57bddffbed3c0ea25a0a814ac90ba43b` | A3-LLAMA-02: add exact protocol v2 capability |
| `6e0e93b67eb750ba1cbd93bb0db3325fe3caab64` | `b3b2ede47ac2adf7503f8fc36015a734c30232bd` | A3-LLAMA-03: pin audited llama.cpp source |
| `973f0f6b7f1494b210718602c60c2807231ae811` | `d01177be547636202d9498b469c155b0e1b8213a` | A3-LLAMA-04: add deterministic GGUF boundary |
| `93d251580bc944e8e7acb32769e8b207be6a5602` | `abedaa8c8f0d01bd32a51a5eb22bdf1349b909ed` | A3-LLAMA-05: add audited portable native build |
| `c7f1bf90058d449756d7e94d6a4f0dfcde8f761a` | `f59c772aa1fb444b5dae5f850fbeb1426fbbe8e8` | A3-LLAMA-06: add stock native execution bridge |
| `5e6f26744557e5e34cc2fa6de07d17e6bfd0c027` | `56689a5189ac4a8ad9e8090da989d6aca2da4ffe` | A3-LLAMA-07: add stock protocol adapter |
| `144f575c885a29f97ab4cb2d94ab1f0881d0e3cb` | `fecc481a2f6de7c817f877c7fdfaea5ecf532feb` | A3-LLAMA-08: add instrumented graph observations |
| `46ccf2be9270f21258b8859fb076635722dd8836` | `98026a8d168def0d8fd31f890569fb2f85e44465` | A3-LLAMA-09: prove repeatability and dispatch identity |
| `af091477656d6399bf0032d9dd3d10357a9fdb1b` | `2291bc4e0e8fff39450693b79849643ae351aa47` | A3-LLAMA-10: record upstream sanitizer pause |
| `77a243bf085d58d1d8da935926fac67084fa27cb` | `1c1177181b9fa5c4df507deeb1309cfbb01c76fc` | A3-LLAMA-10: refresh upstream pause evidence |
| `0fce9e500586a18a0fafbbe315e0f7b4937d7610` | `c8d2a48eeef2f03178ee3568eb75ff70d21ecd0d` | A3-LLAMA-10: validate identified arithmetic correction |
| `268b9caf7125d5549ab60a6ce86f33bf6b579369` | `c5ed55bb81c507c447c2edbdf2f2a82576f789d6` | A3-LLAMA-10: record final validation evidence |
| `346747711f14aebcc32e847283814da737999fbe` | `7e16b2a1f963b16f3d03c57d895181934bfd3b8d` | A3-LLAMA-10: canonicalize candidate source identity |
| `fa14c8abd80a4b1de3f8d4b98a3a708f6be6b107` | `c694f5d0303374f15d87640bdf08847f46b3a3ae` | A3-LLAMA-10: shorten disposable source staging |
| `b6136f59c5fbb1284410fba273baf42ff55b8221` | `523cf3977a911b1881e0fc7e3ad989a9e8ac0e87` | A3-LLAMA-10: record remote sanitizer pause |
| `9c576d848d2f9a1c89d38adb4f2f94c843424f63` | `23ee6a444508d0b25bd6fa163276f9997dee73c2` | A3-LLAMA-10: pin the native Windows toolchain |
| `e25b6cd408f8c5ed6c1395746ddd042f9367a24f` | `946cbba55d5025a087fc033504c3c0f27deee0c5` | A3-LLAMA-10: select clang-cl for Windows proof |
| `3a6551479f7f3707db7b45386148c1ba072ba5be` | `14f0dbd557b395e91f30470eca2d7a34ff632d4c` | A3-LLAMA-10: enforce bridge exception boundary |
| `2a57aed1770938eeab7c17ff678c5e511bcd903b` | `312eaff4d3f5d4770881f015be8b61252a678b3e` | A3-LLAMA-10: link Windows registry imports |
| `50a0b49344e18fd0419701bec574984c85874f73` | `cf07ac5ec6ad40585c37931e89f9059e0bac79c7` | A3-LLAMA-10: record Windows portability evidence |
| `89166f9ecf1ea53957705b5cf8987d6c79addfdc` | `5964ae9ba177e2ed4d92f2e52106569da53f143c` | DV-00: add audited product validation program |
| `dc70d8e543d7998ea74359951d449551647c4afd` | `876dc7dd45251558e4396959852511dc42f96e8e` | DV-01: add audited offline validation tooling |
| `c0dc8b680871f335777e5adb35fa5918d6446469` | `9ab60aa7eefecaef30a7c92bfb820884b1e93d1b` | DV-00: record approved thin-layer adoption plan |
| `817e335d37d3c6af7c3cfc3aeb4205298a91bc73` | `9c3ec7d679f25da2eedeec5d9ee9e31c04eed7ea` | DV-01: add audited sourcing channel options |
| `b369f3d101c6979bd4ffe15cdfcfac788fa399f8` | `ade3af3293b56dec33518fbc832f33454e9da42e` | DV-01: link sourcing channel research |
| `0ef1402db6408ef2c1cc1e234e8f9c317a1f15e7` | `0e57614dec8ede4f13a4a004fd7f7f1e0acdc357` | CI: temporarily disable automatic workflows |
| `0dc42b32f3f8b8c7addfdd285ac95132460f78b1` | `d9627317f685b44c5ba3e83b45e59c4ac98ea98e` | PLAN: record Gate A completion execution plan |
| `719b3ada534973280b5c86385f454bc0e805e62e` | `3f454b659522c21d02d95879fb15a7f3bee1bdd3` | GATE-A: record scope-premise audit |
| `c98f469366c7f20ec1efa3dfb455fc1343d4c22b` | `53e55ac81a4b2da662f6b9cc5e5acc016d7b97fb` | W0: record b10107 UBSan retest |
| `b5ef517193912217d93bbc855618a68cdb8fb3f8` | `776001ef076967e54676f3cfa3bdc52ceae80023` | GATE-A: add scope audit evidence |
| `5f45adbb4af29f927f058ba960762d66b28cdccb` | `5e8deb6fbaa44d5277fdc083011b1c805ae6a927` | PLAN: revise Gate A completion sequencing |
| `6fdb7c8c2ced8a689e5310ae9aac400c23b07b4a` | `689397a5514ccc63f60eb9f9203a064aa946c4b7` | PLAN: accept Gate A revision 5 |
| `313be2572f07e016d446b691cac650797a125116` | `ecabbcf7f0ef4f22c98bf863724e6aed0a5aca84` | W1.0: draft trusted replay scope |
| `9740c35886b9eb059f2832b95cae84d35917ee3c` | `92d6a288c5c4a644cd20843ba5f325f9fed51be8` | W1.0: accept trusted replay scope |
| `02f1cbb1cadf2f706a02fb955e6eaa6763c48264` | `75ceb5c9a8291cfc1a9682acadf294e8a53fc294` | PLAN: revise W1.1a controlled ISA baseline |
| `c8f1dfe2b615e02dbc82eb8d64f0f0b20336964e` | `fc2c0a1203d7d0ad821017561c16dc41c9ba09a7` | W1.1a: accept Candle AArch64 FP16 amendment |
| `ec14ebb50828994faad01e6abab0b2cf69ca4aec` | `90c2ee80c8d3ff49930caa70aca3cb41a6468b5a` | PLAN: authorize Candle AArch64 FP16 evidence |
| `a6b0a1c0e0c6a5a6f24d210327beaca408716a0f` | `1ee95ff1fa0b10473e81eb5d79e242a9cef2ed68` | W1.1a: enforce controlled Rust ISA evidence |
| `3182a37eae7c3ae3101803d9faebf6cf112bc968` | `bd0fefa7c3e9fbe45fb3277fc079756045d36d34` | W1.1b: accept verified execution provenance contract |
| `931c9af8d3a242bf4d22540947d20aea9d4df3c5` | `1f08c45f3123deb5e70d797ae0a7e713e6850885` | PLAN: authorize verified execution provenance |
| `c73d0e07c93c02ececa1e42196c3affd8e9cb51e` | `c50deae13f185f42a4982e270c98a535e605b685` | W1.1b: bind controlled build evidence to reviewed profiles |
| `a46af91490e311e056c67eb026ee00877eba177f` | `70c3ae9da17b50888c69ac6703d846d42e7788f3` | W2.4: pin the capped generator choice sequence |
| `92b1485e7373b9370cfb054b0d02ca5f1ec38d8c` | `e1c0f3446212ae5e0d0382a74268ace7d4faaf28` | PLAN: correct the historical llama.cpp issue references |
| `d9445cf69e23e1716b6e7b9d5fccb6986fd22150` | `0877c46878e96509bd2b131aa87d05f3e2f07c2c` | W1.1b: ignore machine-local agent tool state |
| `add24cc82aabfa810d2ba998b239ebecd17d4796` | `c10caeae813eaf0b3b94259b6519c87585329b62` | W1.1b: strip one nested launcher level in the compiler witness |
| `e42a3a4d9d03db216c4fc923cc3e74061833b462` | `1e243a66b7754fb98965ea4b194682d39bfdeec3` | PLAN: record Revision 9 and propose the auditable-proofs successor |
| `c6ec963fe5adf1a4f0dc4aa846d0570a1d46baac` | `393f54de0a72aac377ab67093bf46d762497abf0` | W1.1b: pin the reviewed rustdoc for doctest compilation |
| `b94d2eea0f297a92060ad718f2068ca36e4d0833` | `7d8a084307e11d0a07d355e54bef8a9bc573643b` | W1.1b: accept the auditable proofs successor |
| `b2c3d85d28e26383ca2fbdeec2928b620769f86c` | `acb71cd0aa6f10a0be725dcda471452a650d3c57` | W1.1b: ignore the machine-local session baton |
| `9136fb59ea2f0448a2be7fff7cdd9591aff88768` | `83cff6e31a55b63609e35df5f23fd349940d7993` | W1.1b: add the FMA contraction classification probe |
| `4fe3dc0b7e2fbdab656d8ffcdf0ae630c4659813` | `0b4718bafa33f476327dd46173aedf467873f299` | W1.1b: add the fast-math absence and capability-vector probes |
| `00eb5cc6636405032fbea165f9cc7e9c2df2a2ec` | `7c2d1e5accbea76565145e93b89df9d46885cb8b` | W1.1b: add the bounded Apple dyld closure resolver |
| `09b8a5b2c89beb7141d0b973b8dd7082c72f22c9` | `c49d3d6bfbb986168055433307f12b2167ba7fe2` | W1.1b: compile probes from the archived checkout |
| `7a73986a7f1d0ec89931810e50d2c337ea41e5ae` | `ae5dd673460e136e5385128fff33bfc6340f04ff` | W1.1b: flip the reference profile to measured probe expectations |
| `46fcc4c699e395e702806a8d3e8b2852e5af2467` | `62edff125bf7bd7210ef78e5c4fecb89d73dbb6a` | W1.1b: hash closure components from a single read |
| `21c37cc705f8929b83e6401b3a28359997652d3a` | `74d7bcf3035c71b1dd08569ee7725a5fba8c6f79` | PLAN: record Revision 10 and the reference-profile flip |
| `daec2705a5748c7fd6580f201ac8937820b6a6e7` | `3b4a32d71c0dfbe059556b0b1929b78b11d7735f` | W1.1b: propose the candle closure and source-compiler probe successors |
| `d5d27923b08960fc08dddb82b4da85917d75b974` | `f7fd2a48ee3b0ea9c30c9680276c6a78763333aa` | W1.1b: amend the successor records after review |
| `cd61340783cd86bf13e0ed0241deac3a689cf222` | `b8a6e103c88d6a7acdae74b69710601bfef4e405` | W1.1b: accept the source and compiler probe successors |
| `55fa771e5af756d4941de13e75672aee4325dd93` | `bc85379a94e7a9f8e58162866059dc63bd40fb0a` | W1.1b: flip the candle profile and record source compiler evidence |
| `04de5d565d875d607b715545490f98c32b30cec9` | `f99c5e89a5d4cccf0511e3899cc982b04e848a27` | PLAN: record Revision 11 and the accepted W1.1b successors |
| `5193de2478cb746474bebe51068e09de94b62ad8` | `4be58416ff4787169cca9b28ccb748cacb3128e9` | W1.1b: propose the shared-cache identity successor |
| `691bdce400312a378613f32ffafd167637cbeaf8` | `40cd50d324a03e8f5f8135b73b22839a40c0cfaf` | W1.1b: accept the shared-cache identity successor |
| `268f08c5913f7cee4f9e99b834afa3cac1fc0abc` | `38fde598833d68750154c2c42ccb8763cbd40838` | W1.1b: implement the shared-cache component identity |
| `acbbbd309461899a7de4ed49b60ea12a389e4451` | `c15a85cdb7e6edc404afc2d7ac808b4ac1370b46` | DECISION: accept Gate A execution-surface course correction |
| `8522f68c7f32c4b70b43d178d66228546efac747` | `f6e10462a26b6ade4b142ef8ad1e9c6d5b9f5bd9` | WI-1: materialize generated fixtures and add campaign CLI |
| `67672779442ad4b82c64c65a325ff6541ad76106` | `204fc47c224dc71e41373b781abb1b9b69f7749c` | Gate A: record 1000-fixture structural-validity evidence |
| `63d58a9d82600d3f69da449bf557ca3c0671260d` | `7f0c7eaf30e5df1b0dd32f1e1244aa07825a5662` | W2.1: add policy-inert localization metrics |
| `aa28c658f54acdb9e22068418ebb92e095494fbb` | `5d69c59217966ce0a2cbc47535df490551c54999` | W2: ground fault semantics and complete prior-art audit |
| `de201680862bfe86154284b8845a0ea3ad075f25` | `2595c59987d97eb5e738d182ce32f53b1300dbda` | W2.2: bind semantic fault ground truth |
| `13d69cc08ac7d7c29a1d80a79c20cbe27ea031ba` | `d3990d9795887a756a85fd69d4eecc5f391346fb` | W2.2: complete semantic fault ground truth |
| `5fda6e7ef092a61bb48a1821c20c1940ec958086` | `aa0ba20854b0827f6779d7968f0f89716523660c` | W2.2: bind ground-truth campaign identity |
| `986631fa863f6fa6c8a2021a49a9ed2983145ded` | `590bb12c4038cb8872b59b8f7bdd6f84a704887d` | W2.4: make generator choice sequences replayable |
| `8cd13a3601fe46fb02474465b97794867528ef7c` | `6ecc3926151e83adc811671c414160f979ef4620` | W2.2: add detached campaign verification |
| `2f823cb402c0479d493d36220561728d7a985dbe` | `2289b24dc3d6de25011a3a968ccd0c4f24aeec1a` | DECISION: preregister W1.P calibration evidence |
| `34cea38615ea775a3aa254f28b1b79b57187acf5` | `513ddd294d3870bc4cb16c45f3a92693d59f52a2` | W1.P: expose final-logit evidence extraction |
| `52af181849759a6c6ed4ce24775c3a82ecc9b2d9` | `572026d77a9f27acf0d569310178d9bc1bb9518a` | R1: extend current testing and reduction prior art |
| `2eda9ab83a2c0c0e29525b3cae80f55b1aa2549f` | `023f9acfc1158471134d3d28535475ae83bd9eb5` | DECISION: freeze W1.P metric derivation |
| `5916bae90c4c4de33cfab7c3505a8035c8de7ffc` | `4ca28d65cea16685a86c38d2c188f36649c96371` | WP-00: add Gate A execution plan |
| `a80ad1e05d6c93d43c6f2fd08cc1880892dee41d` | `beaf1303a23360646e63389abc2feae5ce5e153a` | WP-01: clear clippy gate and fix full-sequence pair relation |
| `c8a5dbf4a716602cc1d3dab84b800ea3c707f94c` | `c99a0d96bdbac105906a1715179cd67b149f35ee` | WP-01: enforce 38-slot preregistered roster wrapper |
| `e93ee75b290ba627f21db9847a8dd910cb3d3da6` | `08033d9ed6b41c1beb3b2c606e75140e67c2bc06` | WP-02: add pure I/O-free calibration derivation |
| `619946cc2b2dbfa32e1e8a2a048d1e9233f355fb` | `068ce709f634977ec2db6b676a6a0d5974e1ff0b` | WP-03: add exact calibration roster collector |
| `99861687ebfb920ac016a8fde1056eb4bbcd0fbe` | `9517f79c8e7f58047a2374afe17b0a32181a8ffb` | WP-06: add replay result schema carrier |
| `67d529aceeb07c68330f4bfca71d03e4eca8de6c` | `698a49b9105d5ecdf6e5413d8046d5de6f871ec0` | WP-06: add reviewed-executable allowlist and replay entry |
| `a0e23d69b5b1f62c0813c702c991404238750045` | `8209e6380d52bf3e99ba0f0fbcd1d3487164a335` | WP-06: open fixtures by content identity for replay |
| `1b51151580912a3a2f20990de9c1c285a26e18e6` | `63d7d0580d872793e16147d6a2cd6c1a4a0641fb` | WP-06: add replay subcommand and reviewed execution path |
| `4f1bd151620ec90b0fbb365215a4278b5005f9e6` | `62d070c29a414072c0ef4055ec58f15db9929934` | WP-06: add replay subcommand tests and self-contained replay path |
| `c4b71dee9bbc244d08ff1a6935721185ff3c9a71` | `5be7dbd77b5c3bd01968bced94d68c21db97e72a` | WP-04: complete real scalar collection surface with constructed-control constructor |
| `3e3b79cb872c034a51a1e916dfa619baa23ba1e8` | `dfb879683aa7c66b9112e701bcbdef33d4b3b269` | WP-04: record W1.P v0 real-collection validation transcript |
| `1a7b5ad01927a52cbc94973062b5891b49098c25` | `61cc4bf566851fca92c2ef65e4c2e1e73e28ac59` | WP-04: split real-adapter test into load-independent and strict contracts |
| `fec5b0416c01f80741b5b7a044f71cd705ded51b` | `1b8e7ddd07175bb09ae236aedefa2845bc7c244a` | WP-04: add workspace-wide canonical-JSON round-trip proptest |
| `6c0b93cf136e19ff772baa0188584a23278377cc` | `1f19e295a5cc374eed0a8b941a1c2f7c35459bbd` | WP-04: anchor the load-independent constructed-controls sub-identity |
| `d39a29ddb0d6c5d6a789c04e5427cbb7fdbdfc3a` | `1cf9ce9163619739825a9fd64fee3af301642b99` | WP-10: add hermetic predicate-injective reducer skeleton |
| `c7d3917ba40a37797d0a7545ac270c1f7e1e031f` | `3ee5cf53fc2a4411cc043e0e142e8f985cd55867` | WP-06: serialize replay result through strict RFC-8785 canonical JSON |
| `2149e4423ea83bf3e4520abb91c86c14ff2f7f50` | `aef595c861023d1f3a3874d497c64ebc4313bf44` | F-10: accept successor v0 - confirm comparison policy unavailable after evidence review |
| `15f9d36e1e6da483a56fa5fbc812d552c606b794` | `529462fbf89b1ebef2deebc87b821b3a651e1bc0` | WP-07: add policy-bound comparison-result typestate and campaign-manifest binding schema |
| `a64a06b31480147bf510eb8a41be8b3b0311a320` | `3955639f666ec767fb43d9f841fcbc5772ead702` | WP-07: seal verdict outcomes against byte forgery through from_canonical_json |
| `56b63f5fb081a1b5f9cb98b2c34ce8236076d929` | `835c21085512aa280e259171a63aaa0b458ce7a1` | WP-08a: add campaign driver scaffolding against the unavailable-policy typestate |
| `65aad1cb6b8171692f3634c1c51ed0582c7d46f9` | `043a71b86dea1d7846e2fb35a46820dc63c2b1d9` | F-10: draft negative-control alert interpretation (frames the decision, fixes no value) |
| `93f497116268fee0a01ee904995528e947998be7` | `becac739d5499754de62d942caefe6a6539b053a` | WP-08b: add strict RFC-8785 canonical serialization to campaign evidence carriers |
| `d2d18f53d09f0fcdb738b73c528c28a8e38e5004` | `ff799c6a3d7b2f1df69b31f9c95931615261ab13` | F-10: unblock second engine with recorded cross-engine divergence |
