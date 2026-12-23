# 加入我们！ · Contributing

**中文** · [English](#english)

不用先写出一整篇。改一句不顺的话、指出公式哪里不对，或者问一个好问题，都很欢迎。

## 先选一件小事

还没想好做什么？[路线图](community/roadmap.md#contribute)列了可以独立完成的小任务和未来方向。不要为了赶进度，把没写完或没验证的内容标成完成。

- **错字、引用、翻译**：直接 fork → 修改 → PR。
- **解释看不懂或发现问题**：用[反馈表](https://github.com/tianyi-zhang-02/cooking-agi/issues/new?template=note-feedback.yml)，选内容纠错、信息过时、解释不清、想加主题或网站问题，贴页面链接和具体段落。不用先知道答案；不确定板块可以留空。
- **新文章、交互图或目录调整**：先开[内容提案](https://github.com/tianyi-zhang-02/cooking-agi/issues/new?template=proposal.yml)，避免重复劳动，再开 draft PR。
- **想长期参与**：先看[板块分工与审核约定](community/README.md)。没有认领的板块由维护者接审，不要求你随时在线。

每个 PR 尽量只做一件事。描述分三块：**Summary** 一两句，**Changes** 2–5 条，**Testing** 一行。不贴聊天原话或长串检查记录。只有仓库所有者可以直接推送到 `main`。其他人的 PR 需要所有者批准、检查通过、审阅意见处理完；获批后再改内容，需要重新审核。

维护者可以手动用[三角色初审工具](site/REVIEW_ASSIST.md)，分别检查技术、讲解、依据与公开边界。默认只在本地生成请求，不调用模型；发送到 API 需要另行选择模型、配置密钥并明确开启。AI 意见要由人核实，不自动留言、批准或合并。公开 issue 一发出就公开，不要把私人进度备份或内部材料交给初审来脱敏。

## 内容怎么写

1. 从具体问题和小例子讲起，再讲原理、假设与局限。长推导可以放折叠块；不要把主线藏起来。
2. 文章的 `.md` 对应中文，`.en.md` 对应英文；仓库首页例外，`README.md` 是英文，`README.zh.md` 是中文。尽量同 PR 更新；只写一种也可以先开 draft PR，说明怎么补齐。CI 会检查双语结构，合并前需要通过。
3. 术语统一放在 `site/glossary.tsv`，不反复手写括号解释。公式用 `$...$` 或 `$$...$$`。
4. 代码放在相应章节的 `code/`，写清运行方法；图尽量提供 SVG 或生成脚本，外部素材说明来源和使用许可。
5. 给事实和关键结论附公开来源。实验写明条件，区分已验证、假设和计划；没有结果也可以记录。
6. AI 可以协助，但你要读过、验证过，并在 PR 里说明重要使用方式。不能拿模型输出充当独立审核。
7. 不上传公司内部资料、未公开的面试内容、凭据或他人隐私；即使脱敏，也不把具体公司的内部案例搬过来。

## 目录和本地检查

站点只有一个板块「基础与原理」（`learn/`），分六个区：原理、运行、应用、动手四个区共 14 条学习线，延伸和前沿是两个书架（`site/nav.toml` 的 `[[area]]` 和 `[[zone]]`）；旁边是「编年史」和自测题。面试专用的复习和项目实战（原来的 `interview/`、`practice/`）在 2026-11 撤下，只保留讲知识的笔记。文章仍放在各自的主题目录；只调整导航时不要搬文件，避免已有链接失效：发布过的地址要么还是页面，要么跳转。网站上普通地址 `X.html` 是英文版，并跟随读者自己保存的语言选择；中文版是 `X.zh.html`。论文来源直接附在相关文章里，不再单设一级栏目。

```bash
pip install -r site/requirements.txt  # 和 CI 相同的版本
python site/collaboration.py
python -m unittest discover -s site/tests
python site/leakcheck.py
python site/paritycheck.py --strict
python site/build.py --serve
```

打开 <http://localhost:8000>。改动布局或交互时，同时看看手机宽度、键盘操作和另一种语言。只有 main 会部署，PR 检查不会发布站点。

浅克隆可以预览。贡献者名单按本地可见的提交和共同作者记录归并；历史不全时，名单和参与日期也可能不全。需要核对完整名单时，在浅克隆里运行 `git fetch --unshallow` 再构建。发布流程已经取了完整历史。

新增导航 group 或调整板块联系人时，更新 `site/collaboration.toml`；目录变化后运行 `python site/collaboration.py --write` 同步路径。请先征得联系人的同意。联系人的职责是帮忙看内容，不会因此获得写权限或正式批准权。

## 署名与参与

原创代码按 MIT、原创笔记按 CC BY 4.0 许可，见[许可范围](LICENSE.md)。提交贡献前请确认有权按对应许可分享；保留已有署名，第三方素材单独标明来源和许可。旧贡献没有明确授权的，需要先确认，不能直接替原作者同意。

代码与笔记署名来自 main 的提交和 `Co-authored-by`；合并时请保留。审阅、提问、翻译和纠错也可以在[贡献记录](https://github.com/tianyi-zhang-02/cooking-agi/issues/new?template=add-me-to-the-crew.yml)里附链接，经本人同意后补到[首页的贡献者名单](README.zh.md#contributors)。提交数不是质量排名，也不决定权限。

AI 协助没有单独提交署名时，维护者可以在 `crew.toml` 的 `[[ai]]` 条目中补充工具名称和中英文参与说明。不填猜测的提交数、日期或 GitHub 账号；之后出现对应的提交署名，会自动合并到同一个身份。

地图只收自愿提供的国家或地区，不要填地址。自己可以提 PR 更新或移除 `crew.toml` 的条目，维护者核实后合并。感谢记录在 `site/collaboration.toml` 的 `acknowledgements`：每人一项，包含 `login`、`zh`、`en` 和 `evidence`（本仓库 issue / PR 链接数组）。没有记录时保持空数组，不编造贡献或提前列朋友的名字。

尊重不同意见，不做人身攻击，不发广告。一般问题先沟通；严重或反复滥用才限制参与。详细规则和需要拍板时的做法，都在[协作约定](community/README.md)。

---

<a id="english"></a>

# Contributing

Fix a sentence, question a formula, or ask about something unclear. You don't need a complete article to contribute.

## Start small

Not sure where to help? The [roadmap](community/roadmap.en.md#contribute) lists small tasks and proposed directions. A deadline is not a reason to mark unfinished or unverified work complete.

- **Typos, references, translations:** fork → edit → PR.
- **Questions or corrections:** use [feedback](https://github.com/tianyi-zhang-02/cooking-agi/issues/new?template=note-feedback.yml) and choose a correction, outdated information, explanation request, topic request, or site problem. Link the page or passage; no solution is required, and the area can be left blank.
- **New notes, visualizations, or navigation changes:** open a [proposal](https://github.com/tianyi-zhang-02/cooking-agi/issues/new?template=proposal.yml) before a draft PR to avoid duplicate work.
- **Ongoing involvement:** see [area contacts and review rules](community/README.en.md). Maintainers cover unassigned areas; constant availability isn't expected.

Keep each PR focused. Use the template: **Summary** (one or two sentences), **Changes** (2–5 bullets), and **Testing** (one line). Leave out private chat quotes and long check logs. Only the repository owner can push directly to `main`. Everyone else opens a PR, addresses review comments, and needs passing checks and the owner's approval. If the diff changes, the owner reviews it again.

Maintainers can run the optional [three-role review tool](site/REVIEW_ASSIST.md) for technical accuracy, teaching, and evidence/safety. It prepares requests locally by default. Remote calls need an explicit model, key, and opt-in. Humans verify the findings; the tool never comments, approves, or merges. Issues are public immediately, so never submit private progress backups or internal material expecting AI to sanitize them.

## Writing notes

1. Start with a concrete question and example, then explain the mechanism, assumptions, and limits. Fold long derivations, not the main argument.
2. Pair Chinese `.md` articles with English `.en.md` files. The repository homepage is the exception: `README.md` is English and `README.zh.md` is Chinese. A draft PR may start in one language with a plan to add the other; bilingual structure checks must pass before merge.
3. Put recurring terminology in `site/glossary.tsv`. Use `$...$` or `$$...$$` for math.
4. Put runnable examples in the section's `code/` directory with instructions. Prefer SVG or reproducible figures; credit external assets and check reuse permission.
5. Cite public evidence, state experimental conditions, and distinguish verified findings, hypotheses, and plans. Negative results are useful too.
6. Verify AI-assisted work yourself and disclose material assistance in the PR. Model output is not independent review.
7. Do not submit internal company materials, non-public interview details, credentials, or personal data, including redacted company-specific cases.

## Structure and local checks

The site has one area, Foundations (`learn/`), in six parts: How it works, How it runs, Using it and Building it hold 14 tracks, and Go deeper and Still moving are shelves (`[[area]]` and `[[zone]]` in `site/nav.toml`), with Tech history and the self-check questions beside it. Interview-specific review and the project walkthroughs (the former `interview/` and `practice/`) were removed in 2026-11; the notes that teach a topic stayed. Articles stay in their topic directories. Don't move files just to reorganize navigation; every published address must stay a page or a redirect. On the site a plain address (`X.html`) shows English and follows the reader's own saved language choice; Chinese is at `X.zh.html`. Link papers from the relevant articles rather than adding a separate top-level section.

```bash
pip install -r site/requirements.txt  # the versions CI uses
python site/collaboration.py
python -m unittest discover -s site/tests
python site/leakcheck.py
python site/paritycheck.py --strict
python site/build.py --serve
```

Visit <http://localhost:8000>. For UI changes, check narrow screens, keyboard navigation, and both languages. Only main deploys; PR checks do not publish the site.

A shallow clone is fine for a preview. The contributor list combines authors and co-authors from the available commits, so people or participation dates may be missing. To audit the full list, run `git fetch --unshallow` in a shallow checkout and rebuild. The publishing workflow already fetches the full history.

Update `site/collaboration.toml` when navigation groups or area contacts change. Run `python site/collaboration.py --write` to sync paths after navigation changes. Ask before listing someone as a contact. This role is for content feedback; it grants neither write access nor formal approval rights.

## Credit and participation

Original code uses MIT; original notes use CC BY 4.0. See the [license scope](LICENSE.md). Submit only contributions you have authority to share under the relevant license. Preserve existing credit and identify third-party materials and their terms. Earlier contributions without clear permission need confirmation rather than assumed consent.

Preserve main-branch authors and `Co-authored-by` trailers when merging. Reviews, questions, translations, and corrections can also receive credit in the [contributor list on the home page](README.md#contributors): submit a [contribution record](https://github.com/tianyi-zhang-02/cooking-agi/issues/new?template=add-me-to-the-crew.yml) with evidence and the person's consent. Commit counts do not determine quality or access.

When confirmed AI assistance has no separate commit credit, a maintainer can add its name and bilingual contribution description under `[[ai]]` in `crew.toml`. Do not invent counts, dates, or GitHub accounts. Later commit credits merge into the same identity.

Map locations are optional countries or regions, not addresses. You may propose updates or removal of your own entry in `crew.toml`; maintainers verify requests. Non-commit credits live in the `acknowledgements` array in `site/collaboration.toml`, one record per person with `login`, `zh`, `en`, and `evidence` (issue/PR URLs in this repository). Leave the array empty until there are verified, consented credits.

Be respectful; no personal attacks or advertising. Normally discuss problems first, restricting participation only for serious or repeated abuse. See the [collaboration guide](community/README.en.md) for the full rules and decision process.
