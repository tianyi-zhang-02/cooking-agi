(function () {
  "use strict";

  const ignored = new Set(("how why where which when what who whose much many does did do has have had can could should would will " +
    "the these those that they this its them their there then here about also with using use work works from for was are were " +
    "and not but into under over same both than between differ different difference differences compare comparison versus vs " +
    "please explain help tell show give examples example another more walkthrough suppose say mean relate related affect " +
    "your you we our my is if in as so or by up at be after before just still happen happens any know want like get need make " +
    "really such only all while too numerical numbers correct four debug calculate reduce save an of to on me during it").split(" "));
  const compare = /对比|区别|差别|异同|比较|不同|怎么选|\b(?:compar\w*|versus|vs|differ\w*)\b/i;
  const example = /例子|举例|举个|算例|手算|算一遍|\b(?:examples?|walkthrough|numbers?)\b/i;
  const bareExample = /^(?:能否|能|可以|请|再|那|具体|给我|用|给|个|来|数字|数值|简单|举|算个|算一遍|吗|吧|例子|算例|手算|\s|[?？。!])+$/;
  const subquestion = /^(?:and |but )?(?:how|what|why|which|when|where|can|could|do|does|is|are|will|would|should|explain|show)\b|^(?:以及|还有|那|又|也|再|该|并|还)*(?:为什么|怎么|怎样|是否|能不能|如何|能否|举个|有什么)/i;

  const filler = /^(?:actually|necessarily|instead|whether|despite|one|bigger|high|just|possible|completely|identical|它还|直接|能省|一定|到底省|加大|已经|具体|完全|那个|两个|有用|问题|判断|根本|换成|真的|不能只看|能加|定更|直接用|训练完全)$/i;

  function questions(query) {
    const clauses = query.split(/(?<=[?？；;])\s*|[,，]\s*(?=(?:and |but )?(?:how|what|why|which|when|can|do|does|is|are|will)\b|(?:那|还|再)?(?:为什么|怎么|怎样|如何|能否|是否|能不能|举个))|\s+(?:and|but)\s+(?=(?:how|what|why|which|when|can|do|does|is|are|will)\b)/i)
      .map(part => part.trim().replace(/[?？；;]+$/, "").replace(/^(and|but)\s+/i, "")).filter(Boolean);
    if (clauses.length < 2 || !clauses.every(part => part.length >= 2)) return null;
    if (!subquestion.test(clauses[0]) && !/吗|呢|什么|怎么|为何|如何|为什么|区别|比较|哪|多少/.test(clauses[0]) &&
        /^[,，]/.test(query.trimStart().slice(clauses[0].length))) {
      clauses.splice(0, 2, clauses.slice(0, 2).join("，"));
    }
    if (clauses.length < 2) return null;
    if (!/[?？]/.test(query) && !clauses.some(part => subquestion.test(part))) return null;
    return clauses;
  }
  const continuation = /再讲|继续|具体|然后呢|展开|为什么呢|详细|还有呢|为什么[？?]?$|\b(?:more|detail|then|why|continue|elaborate)\b/i;
  const worked = /举例|例如|假设|比如|设有|算例|手算|例子|\d\s*[×=%→,]|[=×]\s*\d|\d\.\d+|\b(?:example|suppose|imagine|consider|say we|take two)\b/i;
  const uniformGroup = /\[\s*(\d+)(?:\s*,\s*\1){2,}\s*\]/;
  const equal = /全同|全答?[对错]|都[是为] ?[01]|都一样|同分|相等|\b(?:equal|identical|tied|all .{0,30}same|(?:all|every) .{0,24}(?:zero|one|pass|fail|correct|incorrect))\b/i;
  const debugFollow = /^(?:(?:那|要)?(?:怎么|如何)排查|how (?:can|do|would|should) i debug (?:this|it|that))[?？。! ]*$/i;
  const amount = /省多少|多大|多少|几倍|how (?:many|much)|how big/i;
  const quantity = /[0-9]+\s*(?:[×%/]|[.]\d|[GMKT]i?B\b|倍)|[\[,，]\s*\d|[01] ?[，,]\s*[01]/i;
  const skip = /^(?:参考|延伸阅读|相关阅读|继续阅读|下一篇|相关论文|自检|自测|references?\b|further reading|see also|next steps|read next|self.check)/i;

  function clean(text) {
    return text.normalize("NFKC").toLowerCase().replace(/[-_\/·–]+/g, " ")
      .replace(/([a-z0-9])(?=[㐀-鿿])|([㐀-鿿])(?=[a-z0-9])/g, "$1$2 ").replace(/\s+/g, " ").trim();
  }

  function contains(text, key) {
    let at = text.indexOf(key);
    while (at !== -1) {
      if (!/[a-z0-9]/.test(text.charAt(at - 1)) && !/[a-z0-9]/.test(text.charAt(at + key.length))) return true;
      at = text.indexOf(key, at + 1);
    }
    return false;
  }

  function vocabulary(notes) {
    const aliases = new Map();
    for (const forms of [["pre ln", "pre norm", "前归一化"], ["post ln", "post norm", "后归一化"],
      ["rank fusion", "倒数排名融合", "reciprocal rank fusion", "rrf"],
      ["重排", "重排序", "reranker", "rerank", "reranking"],
      ["生成", "generation"], ["长上下文", "long context", "longer contexts", "long contexts", "longer context"],
      ["top k", "topk"], ["点击率", "ctr", "click through rate"],
      ["掩码", "mask", "masks", "masked"], ["多轮", "好几轮", "multi turn", "multiple turns"],
      ["用户", "user", "users"], ["填充位置", "padding"],
      ["正负样本比例", "正负例比例", "class balance", "class ratio"],
      ["首字", "首 token", "首个 token", "首字延迟", "time to first token", "first token latency", "ttft", "first token"],
      ["输出间隔", "逐 token 延迟", "inter token latency", "itl"],
      ["共享前缀", "前缀复用", "前缀缓存", "prefix cache", "shared prefix", "prefix caching", "share a prefix"],
      ["合并", "merge", "merges", "merging", "merged"],
      ["batchnorm", "bn", "batch normalization"],
      ["相加", "直接相加", "add the scores", "add the two scores"],
      ["梯度累积", "梯度积累", "gradient accumulation", "accumulating gradients"],
      ["减均值", "减掉均值", "subtracts the mean", "subtract the mean", "mean subtraction"],
      ["显存", "memory", "vram"], ["负优势", "优势为负", "negative advantage", "advantage is negative"],
      ["大 batch", "大批量", "large batch", "large batch training"],
      ["吞吐", "吞吐量", "throughput"],
      ["词频", "term frequency", "重复出现", "重复", "repeating", "repetition"],
      ["排查", "定位失败", "往回查", "debug", "diagnose", "trace the request", "locate the failure"],
      ["线上指标", "在线指标", "线上收益", "online metrics", "online results"], ["离线指标", "离线分数", "offline metrics", "offline scores"],
      ["梯度", "gradient", "gradients"], ["归一化", "normalization", "normalisation"],
      ["绝对位置编码", "绝对位置嵌入", "absolute position embeddings", "absolute positional encoding", "absolute position encoding"],
      ["相对位置", "相对距离", "relative distance", "relative position", "relative positions"]]) {
      for (const form of forms) aliases.set(form, forms);
    }
    for (const note of notes) {
      for (const [zh, en] of note.glossary) {
        const forms = [zh, ...en.split(/,\s*/)].map(clean).filter(word => word.length > 1);
        for (const word of forms.slice()) {
          if (/ (?:connection|gradient|example|function)$/.test(word)) forms.push(word + "s");
          if (/ function$/.test(word)) forms.push(word.replace(/ function$/, ""));
        }
        if (forms.includes("negative example")) forms.push("负例", "负配对", "negative pair", "negative samples", "negatives", "false negative");
        for (const form of forms) if (!aliases.has(form)) aliases.set(form, forms);
      }
    }
    return aliases;
  }

  function phrases(raw, aliases) {
    const original = clean(raw.replace(/\\[a-zA-Z]+/g, " "));
    let query = original.replace(/([㐀-鿿]{2})会(?=[㐀-鿿]{2})/g, "$1")
      .replace(/省在哪里|省在哪儿|省在哪|花在哪|怎么省|哪里|哪儿|不一样|之后|拿到|上面/g, " ");
    const groups = [];
    for (const key of aliases.keys()) {
      if (!contains(query, key) || groups.some(group => contains(group.key, key))) continue;
      groups.push({key, forms: aliases.get(key)});
    }
    groups.sort((left, right) => right.key.length - left.key.length);
    const terms = [];
    for (const group of groups) {
      if (!contains(query, group.key)) continue;
      terms.push(group);
      query = query.replaceAll(group.key, " ");
    }
    query = query.replace(/为什么|怎么回事|怎么样|能不能|有什么|是什么|什么是|有没有|可不可以|如何|请问|哪些|区别|差别|不同|异同|比较|对比|怎么|什么|怎样|为何|时候|还是|能否|情况下|原因|影响|举个|例子|算例|手算|举例|能给|一个|可以|讲讲|解释|详细|展开|具体|继续|一下|这个|这些|那个|它们|两个|一样|之间|以及|表现|出现|节省|容易|缓解|一起用|方式|如果|分别|一部分|[的了呢吗吧与是会和在把让那却没涨]/g, " ");
    query = query.replace(/能(?=\s|$)|要(?=除)|上(?=\s|$)|看(?=上下文)|省?多少|处理|能表示|理解|关系|代表|需要|讲一下|请说说|我想知道|请教|我不懂|然后|还有|再讲|介绍/g, " ");
    for (const compound of raw.toLowerCase().match(/\b[a-z]-[a-z]{3,}\b/g) || []) {
      const key = clean(compound);
      terms.push({key, forms: [key]});
      query = query.replace(key, " ");
    }
    for (const word of query.match(/[a-z][a-z0-9]*|\b\d+(?:\.\d+)?[bkmgt]\b|[㐀-鿿]{2,}/g) || []) {
      if (word.length < 2 || ignored.has(word)) continue;
      if (/^[a-z0-9]/.test(word)) {
        const base = word.length > 4 ? word.replace(/([^s])s$/, "$1") : word;
        const forms = new Set([word, base, base + "s"]);
        if (word.endsWith("ed") && word.length > 5) forms.add(word.slice(0, -1));
        if (word === "backprop") forms.add("backpropagation");
        terms.push({key: word, forms: [...forms]});
      } else {
        if (word.length <= 6) terms.push({key: word, forms: [word]});
        for (let index = 0; index < word.length - 1; index++) {
          const key = word.slice(index, index + 2);
          terms.push({key, forms: [key]});
        }
      }
    }
    for (const formula of raw.match(/\b[a-zA-Z]\s*=\s*[a-zA-Z]\b|\b[a-zA-Z]_[a-zA-Z]\b|\([A-Za-z](?:,\s*[A-Za-z]){1,4}\)/g) || []) {
      const key = clean(formula);
      terms.unshift({key, forms: [...new Set([key, key.replace(/\s*([,=])\s*/g, "$1"), key.replace(/\s*([,=])\s*/g, "$1 ")])]});
    }
    return [...new Map(terms.map(term => [term.key, term])).values()].slice(0, 24)
      .sort((left, right) => original.indexOf(left.key) - original.indexOf(right.key));
  }

  function intentPattern(query) {
    if (/吞吐|throughput/i.test(query)) return /秒|tokens\/s|requests\/s/i;
    if (/分别测|measure|latenc|ttft|首个 token|首字|time to first token/i.test(query)) return /[0-9]\s*ms|毫秒|milliseconds/i;
    if (/相加|add the .*scores/i.test(query)) return /[尺刻]度|范围|归一化|raw scores|scale|normalize/i;
    if (/没进|没被|漏掉|never made|not retrieved|missing from/i.test(query)) return /只能|没进|没被|漏掉|cannot|can't|never|only .*candidate/i;
    if (/合并后|after merging|验证|检验|check|verify/i.test(query)) return /检查|验证|核对|check|compare|verify/i;
    if (/合并|merge\b/i.test(query)) return /可以合并|合并进|等价|equivalent|merges|can merge/i;
    if (/能省|省了|省什么|save\b|saves\b/i.test(query)) return /减少|省|不用|不必|只需|save|avoid|instead of/i;
    if (/瓶颈|bottleneck/i.test(query)) return /算力|带宽|bandwidth|compute.bound|arithmetic intensity/i;
    if (/更快|提速|加速|faster|speed up/i.test(query)) return /省|不用|不必|重算|复用|重复|recomput|reuse|saves?|faster|speedup|latency/i;
    if (/更容易|easier/i.test(query)) return /稳定|更容易|更稳|梯度|easier|stability|stable/i;
    return null;
  }

  function matches(text, term) {
    return term.forms.some(form => contains(text, form));
  }

  function linked(left, right) {
    return left.links.includes(right.u) || right.links.includes(left.u);
  }

  const selfCheck = /^(?:自检|自测|self.check\b)/i;
  const qa = /^(?:常见问题|common (?:interview )?questions)/i;

  function promptKey(text) {
    return text.normalize("NFKD").toLowerCase().replace(/\\([a-z]+)/g, (_, name) =>
      ({alpha: "α", lambda: "λ", tau: "τ", rho: "ρ", sqrt: "√", approx: "≈", partial: "∂", times: "×"})[name] || "")
      .replace(/−/g, "-").replace(/[^a-z0-9㐀-鿿α-ω√≈∂×+=<>.-]/g, "").replace(/\.$/, "");
  }

  function shingles(text) {
    const words = clean(text).match(/[a-z0-9]+|[㐀-鿿]/g) || [];
    const width = /[㐀-鿿]/.test(text) ? 4 : 3;
    const keys = new Set();
    for (let index = width; index <= words.length; index++) {
      keys.add(words.slice(index - width, index).join(" "));
    }
    return keys;
  }

  const questionIndexes = new WeakMap();

  function indexQuestions(notes, root = notes[0]) {
    if (!root) return;
    const index = questionIndexes.get(root) || {byPhrase: new Map(), exact: new Map()};
    questionIndexes.set(root, index);
    const {byPhrase, exact} = index;
    for (const note of notes) {
      for (const section of note.sections) {
        if (!section.text) continue;
        const check = selfCheck.test(section.heading);
        const blocks = section.text.split("\n");
        const prompts = [];
        for (const [position, block] of blocks.entries()) {
          // a question's problem setup (" 题设：…", " Given: …", as agent_api.question_parts splits it) is not its wording
          const stem = block.split(/ (?:Given: |题设：)/)[0];
          if (stem.length > 360 || /^(?:一句话|in one line)\s/i.test(stem)) continue;
          if (!check && !/[？?]$/.test(stem) && !(qa.test(section.heading) && /[？?]/.test(stem))) continue;
          const prompt = check && position <= 1 ? stem.replace(/^[^:：？?]{1,95}[:：]\s+/, "") : stem;
          prompts.push(prompt);
          const key = promptKey(prompt);
          if (key.length < 6) continue;
          const answer = !check && qa.test(section.heading) ? blocks.slice(position + 1, position + 4)
            .join("\n").split(/(?:^|\n)[^\n]*[?？]/)[0] : null;
          const prior = exact.get(key);
          if (!exact.has(key) || (prior?.note === note && answer)) exact.set(key, {note, section, answer, exact: true});
          else if (prior?.note !== note) exact.set(key, null);
        }
        for (const line of [section.heading, ...prompts]) {
          const keys = shingles(line);
          if (keys.size < 3) continue;
          const item = {note, section, size: keys.size};
          for (const key of keys) {
            if (!byPhrase.has(key)) byPhrase.set(key, []);
            byPhrase.get(key).push(item);
          }
        }
      }
    }
  }

  function closestQuestion(root, query) {
    const index = questionIndexes.get(root);
    if (!index) return null;
    const {byPhrase, exact} = index;
    const hit = exact.get(promptKey(query));
    if (hit) return hit;
    const keys = shingles(query);
    if (keys.size < 3) return null;
    const counts = new Map();
    for (const key of keys) {
      for (const item of byPhrase.get(key) || []) counts.set(item, (counts.get(item) || 0) + 1);
    }
    let best, score = .52;
    for (const [item, count] of counts) {
      const overlap = 2 * count / (item.size + keys.size);
      if (count >= 3 && overlap > score) { score = overlap; best = item; }
    }
    return best;
  }

  function directAnswer(hint, terms) {
    const {note, section, answer} = hint;
    if (!answer || /[？?]$/.test(answer)) return null;
    const sample = lines({text: answer}, note.l, true).filter(line => !/[？?]/.test(line.text));
    let best, score = -Infinity;
    for (const line of sample) {
      const value = terms.filter(term => matches(line.value, term)).reduce((sum, term) => sum + term.weight, 0)
        + (line.position === 0 ? 9 : 0) - line.position - (line.dependent ? 2 : 0);
      if (value > score) { best = line; score = value; }
    }
    if (!best) return null;
    return {note, anchor: section.anchor || "content", label: section.heading, text: best.context};
  }

  function lines(section, language, expanded = false) {
    const limit = language === "zh" ? (expanded ? 175 : 126) : (expanded ? 345 : 245);
    const choices = [];
    const blocks = section.text.split("\n");
    for (const [position, block] of blocks.entries()) {
      const lead = /^(?:一句话|in one line)\s/i.test(block);
      if (/^(?:原文图|from the paper|最近审阅|核对|前置|last reviewed|prerequisite|下面用|面试版|the interview version|[0-9]+ \/ )/i.test(block)) continue;
      const plain = block.replace(/^(?:一句话|in one line)\s*/i, "");
      const sentences = plain.length <= limit && /[。.]$/.test(plain) ? [plain] :
        plain.split(/(?<=[。？！])(?![”」])\s*|(?<=[.!?])\s+(?=[A-Z0-9])/);
      for (let index = 0; index < sentences.length; index++) {
        const sentence = sentences[index].trim();
        if (sentence.length > limit || !/[。.]$/.test(sentence) || /一张表看完|in one table|不涉及|does not cover|^(?:下表|下图|本章|本节|this (?:section|chapter) covers)/i.test(sentence) ||
            /[{}<>\\|]|(?:^|\s)https?:\/\/|^(?:面试版|核对|最近审阅|最后更新|前置|上表|下图|见 |参见|请看|详见|前面|下文|上面|last reviewed|checked 20|the interview version|prerequisite|see also|read next|as above)/i.test(sentence)) continue;
        const next = sentences[index + 1];
        const pair = sentence + (language === "zh" ? "" : " ") + next;
        const text = next && pair.length <= limit && /[。.]$/.test(next) && !/[{}<>\\|]/.test(next) &&
          (expanded || lead || sentence.length < limit * .45 || /^(?:但|因此|也就是|所以|but |so |this )/i.test(next)) ? pair : sentence;
        if (text.length < (language === "zh" ? 10 : 18)) continue;
        const dependent = /^(?:两者|这时|这就|它|这里|这个|这条|因此|所以|另外|换句话说|this |it |they |then |therefore|however|instead,)/i.test(text);
        const before = sentences[index - 1]?.trim();
        const withSetup = before && before + (language === "zh" ? "" : " ") + text;
        const context = withSetup && withSetup.length <= limit && /[。.]$/.test(before) &&
          !/[{}<>\\|]|https?:\/\//i.test(before) ? withSetup : text;
        choices.push({text, context, value: clean(text), lead: lead && !index, dependent, position: position + index});
      }
    }
    return choices;
  }

  function excerpt(row, terms, workedOnly, used, direct, request = {}) {
    const {note, section} = row;
    let best;
    const compoundTerm = !request.previous && request.current?.length > 1 && request.current.some(term => term.key.includes(" "));
    for (const line of lines(section, note.l, workedOnly || request.hint?.exact || request.compound || compoundTerm)) {
      const text = direct.length || line.dependent || workedOnly || request.hint?.exact ? line.context : line.text;
      if (used.size && [...used].some(prior => prior.includes(line.text) ||
          (text.includes(prior) && !(workedOnly && text.length >= prior.length * 1.5)))) continue;
      if (workedOnly && (!worked.test(text) || /代码在|文档|version|202\d[-年]|PyTorch \d|官方说明|official report/i.test(text))) continue;
      if (request.scale && !contains(clean(text + " " + section.heading), request.scale)) continue;
      if (request.amount && !quantity.test(text)) continue;
      if (request.amount && workedOnly && request.focus.length && !request.focus.some(term => matches(clean(text), term)) &&
          !request.carry.some(term => matches(clean(text), term))) continue;
      if (request.equal && /\[\s*-?\d+\s*,/.test(text) && !uniformGroup.test(text)) continue;
      if (request.equal && workedOnly && !equal.test(text) && !uniformGroup.test(text)) continue;
      const support = terms.filter(term => matches(line.value, term));
      if (workedOnly && request.sameTopic && !support.length &&
          !request.focus.some(term => matches(section.head, term)) &&
          !(request.compound && request.previous.parts.some(part => part.note === note && part.anchor === section.anchor))) continue;
      if (!support.length && !line.lead && !workedOnly && !row.heading) continue;
      const referring = request.implicit && request.focus.some(term => matches(line.value, term));
      if (!referring && direct.length && !support.some(term => direct.includes(term)) &&
          !direct.some(term => matches(section.head, term))) continue;
      const score = support.reduce((sum, term) => sum + term.weight * (term.topic ? .85 : 1.4), 0)
        + (request.single && request.amount && /[0-9]\s*[KMGT]i?B\b/i.test(text) ? 17 : 0)
        + (request.compound && workedOnly && /\[\s*\d+\s*,|\bmin\(|\bmax\(/i.test(text) ? 10 : 0)
        - (request.compound && !workedOnly && /^(?:举个|take a |for example).*?[0-9]/i.test(text) ? 9 : 0)
        + (referring && request.intent && request.intent.test(text) ? 24 : 0)
        + (request.compound && direct.length > 1 && direct.every(term => support.includes(term)) ? 5 : 0)
        - (request.compound && /^(?:the (?:first|second|last) row|上面|刚才|前面|想知道|接着可以|these are two|it does not)/i.test(text) ? 12 : 0)
        + (request.intent && request.intent.test(text) ? 10 : 0)
        + (request.compound && request.carry.some(term => matches(line.value, term)) ? 7 : 0)
        + (request.compound && request.current.some(term => term.forms.some(form => line.value.startsWith(form))) ? 9 : 0)
        + (request.single && request.current.length > 1 && request.current.every(term => support.includes(term)) ? 14 : 0)
        - (request.compound && /^(?:这[是种里]|它|但|所以|两者|it |this |those |these |so |both |and )/i.test(text) ? 13 : 0)
        - (!request.hint && /(?:^| )(?:(?:one|two|three|four|five|six) questions|[一二三四五六七八九十]+[道个]问?[答题]|复习题|想看代码|^从这里开始|^两篇回答|^想知道|^接着可以读)/i.test(text) ? 12 : 0)
        + (request.compound ? support.filter(term => direct.includes(term)).length * 4 : 0)
        + (request.anchors?.filter(term => support.includes(term)).length || 0) * 5
        - (request.compound && line.dependent ? 2 : 0)
        + (request.equal && equal.test(text) ? 14 : 0)
        + (request.equal && equal.test(text) && /减去|减均值|优势值|梯度|gradient|advantage|subtract/i.test(text) ? 9 : 0)
        + (request.equal && uniformGroup.test(text) ? (workedOnly ? 36 : -5) : 0)
        + (request.numbers?.filter(number => text.includes(number)).length || 0) * 7
        + (request.scale && line.lead ? 14 : 0)
        + (request.amount && !workedOnly && /\d+\/\d+|\d+%|四分之一|quarter/.test(text) ? 14 : 0)
        + (request.comparing && !request.hint && support.length > 1 && /share|共用|相比|相反|whereas|unlike|instead of/i.test(text) ? 8 : 0)
        - (request.comparing && !request.hint && !workedOnly && /^(比如|for example)/i.test(text) ? 7 : 0)
        - (/可以打开|想看代码|想看推导|open the .*lab|see the .*lab/i.test(text) ? 10 : 0)
        + (support.some(term => term.key.includes("=")) ? 10 : 0)
        + (request.reason && /^(?:一句话|不会。|因此不能|注意|“|this does not|however)/i.test(text) ? -4 : 0)
        + (workedOnly && quantity.test(text) ? 8 : 0)
        + (workedOnly && request.focus?.some(term => matches(clean(text), term)) ? 9 : 0)
        + (workedOnly && request.topics?.filter(term => matches(clean(text), term)).length || 0) * 9
        - (/^(?:不会。|是的。|没有。|同理，|No\. |Yes\. |Likewise,)/i.test(text) ? 5 : 0)
        + (request.reason && /因为|所以|原因|只有|相消|才会|才能|不变|because|therefore|cancels|so that|which means/i.test(text) ? 3 : 0)
        + (line.lead ? 3.5 : 0) + (direct.length && support.some(term => direct.includes(term)) ? 5 : 0)
        + (workedOnly && /\d+\s*(?:[×→=]|[.]\d+)/.test(line.text) ? 4 : 0)
        + (/因为|不等于|而是|意味着|只需|不需要|分别|不要求|because|rather than|instead of|without|unlike/i.test(line.text) ? 1.5 : 0)
        - (line.dependent ? 2 : 0) - Math.min(1.8, line.position * .15);
      if (!best || score > best.score) best = {text, score, support};
    }
    if (!best) return null;
    return {note, anchor: section.anchor || "content", label: section.heading || note.t, text: best.text,
      score: row.score + best.score, support: new Set([...best.support, ...row.titled]), mentions: best.support};
  }

  function passagesIn(section) {
    if (!qa.test(section.heading)) return [section];
    const entries = [];
    for (const block of section.text.split("\n")) {
      if (/[？?]$/.test(block)) entries.push({...section, head: clean(block), text: ""});
      else if (entries.length) entries.at(-1).text += (entries.at(-1).text ? "\n" : "") + block;
    }
    return entries.length ? entries.filter(entry => entry.text).map(entry => ({...entry, prose: clean(entry.text)})) : [section];
  }

  function create(items, language) {
    const notes = items.filter(note => note.l === language);
    const aliases = vocabulary(notes);
    if (!questionIndexes.has(notes[0])) indexQuestions(notes);
    const rows = notes.flatMap(note => note.sections.filter(section => section.text && !skip.test(section.heading))
      .flatMap(passagesIn).map(section => ({note, section})));
    const cache = new Map();

    function lookup(term) {
      if (cache.has(term.key)) return cache.get(term.key);
      const hits = [];
      for (const row of rows) {
        const {note, section} = row;
        const title = matches(note.title, term);
        const head = matches(section.head, term);
        const body = matches(section.prose, term);
        if (body || head || title) hits.push({row, title, head, body});
      }
      const frequency = hits.length;
      const weight = 1 + Math.log((rows.length + 1) / (frequency + 1)) * .5;
      const topics = new Set(hits.filter(hit => hit.title && matches(hit.row.note.name.split(/[:：]/)[0], term))
        .map(hit => hit.row.note));
      if (!topics.size) {
        for (const hit of hits) if (hit.head && hit.row.section.head.startsWith(term.key)) topics.add(hit.row.note);
      }
      const topic = topics.size > 0 && topics.size <= Math.max(4, notes.length * .055);
      const result = {...term, weight, hits, topic, topics};
      if (cache.size >= 96) cache.delete(cache.keys().next().value);
      cache.set(term.key, result);
      return result;
    }

    function namedOverview(query, current) {
      const name = clean(query).replace(/^(?:请)?(?:讲讲|解释|介绍|说说|explain |tell me about )\s*(?:一下)?/, "").replace(/[?!。]+$/, "");
      const note = notes.find(candidate => candidate.name.replace(/[?!。]+$/, "") === name);
      if (!note) return null;
      const sections = note.sections.filter(section => section.text && !skip.test(section.heading));
      for (const section of sections) {
        const lead = lines(section, language).find(line => !line.dependent);
        if (!lead) continue;
        const first = {note, anchor: section.anchor || "content", label: section.heading || note.t, text: lead.text};
        const branch = followReference(first, current, new Set());
        const parts = branch ? [first, branch] : [first];
        return {parts, excerpts: true, terms: current.slice(0, 8).map(term => term.key)};
      }
      return null;
    }

    function assemble(clauses, previous) {
      const parts = [], missing = [], subject = new Set();
      let context = previous;
      for (const clause of clauses.slice(0, 4)) {
        if (parts.length && /^(?:哪一个|哪个|which one |模型还|can (?:the model|it) still )/i.test(clause)) {
          const details = phrases(clause, aliases).filter(term => !filler.test(term.key) && lookup(term).hits.length);
          if (details.length && parts.some(part => details.every(term => matches(clean(part.text), term)))) continue;
        }
        const answer = !context && (debugFollow.test(clause) || bareExample.test(clause)) ? null :
          retrieve(clause, context, null, false, true);
        if (!answer?.parts.length) {
          missing.push(clause);
          continue;
        }
        const first = answer.parts[0];
        const selected = answer.separate ? answer.parts : [first];
        for (const part of selected) {
          const existing = parts.find(other => other.text === part.text || other.text.includes(part.text));
          if (!existing) parts.push({...part, clause});
        }
        for (const key of answer.subject || answer.terms || []) subject.add(key);
        context = {...answer, parts:selected, pinned:previous?.pinned};
      }
      if (!parts.length) return null;
      return {parts, missing, remaining:clauses.slice(4), subject:[...subject].slice(0, 10), terms:[...subject], excerpts:true, compound:true,
        focus:context.focus, amount:context.amount, equal:context.equal,
        seen:[...new Set([...(previous?.seen || []), ...parts.map(part => part.text)])].slice(-18)};
    }

    function retrieve(query, previous, curated, exactOnly = false, single = false) {
      const match = previous?.pinned ? null : closestQuestion(notes[0], query);
      const hint = match?.exact || !single && !previous ? match : null;
      if (exactOnly && !hint?.exact) return null;
      const clauses = !single && !hint?.exact && questions(query);
      if (clauses) return assemble(clauses, previous);
      const wantsExample = example.test(query);
      const comparing = compare.test(query);
      const diagnosing = previous && debugFollow.test(query);
      const pairFollow = previous?.compound && /^(?:它们|它俩|两者)|\b(?:their|both of them)\b/i.test(query);
      const exampleOnly = previous && wantsExample && (bareExample.test(query) ||
        clean(query).split(/[\s?!.]+/).every(word => !word || ignored.has(word) || /^(?:walk|through|put|some|actual)$/.test(word)));
      const keywords = hint?.exact ? query : query.replace(/^(?:换个(?:话题|问题)|换一题|new (?:topic|question))[,，:： ]*/i, "").replace(/全答([对错])/g, "全$1").replace(/不能只看|能用一个|直接用|具体能|能加速|完全一样|会让|换成|一定|到底省/g,
        word => word === "能加速" ? "加速" : " ");
      const parsed = exampleOnly ? [] : phrases(keywords, aliases).filter(term => hint?.exact || !filler.test(term.key));
      if (!hint?.exact && parsed.some(term => /[a-z].*\d/.test(term.key) && !lookup(term).hits.length)) return null;
      const knownTerms = parsed.map(lookup).filter(term => term.hits.length);
      const current = knownTerms.filter(term => !knownTerms.some(other => term !== other && other.key.includes(term.key) &&
        /[㐀-鿿]/.test(term.key)));
      const origin = hint?.exact && (selfCheck.test(hint.section.heading) || qa.test(hint.section.heading)) ?
        {note: hint.note, anchor: hint.section.anchor || "content", label: hint.note.t} : null;
      if (hint?.answer) {
        const direct = directAnswer(hint, current);
        if (direct) return {parts: [direct], excerpts: true, terms: current.map(term => term.key)};
      }
      if (!previous && !curated && !wantsExample && !hint) {
        const overview = namedOverview(query, current);
        if (overview) return overview;
      }
      const prior = previous?.subject || phrases((previous?.terms || []).join(" "), aliases).filter(term => !filler.test(term.key)).map(term => term.key);
      const priorNotes = previous?.parts.map(part => part.note) || [];
      if (previous?.origin && !priorNotes.includes(previous.origin.note)) priorNotes.push(previous.origin.note);
      const context = [...new Set(prior.map(word => cache.get(word) || lookup({key: word, forms: aliases.get(word) || [word]})))]
        .filter(term => term.hits.length && !current.some(other => other.key === term.key));
      const reference = previous && /^(?:哪个|哪一个|两者|这样|具体|which (?:one|is)|what (?:should|would) i|can i |does that|why is that|how much .*\bthat\b)/i.test(query);
      const adjustment = previous && !single && /^(?:增大|调高|调大|降低|减小|换成|what (?:goes wrong|changes) (?:with|if)|would (?:a |more |less ))/i.test(query);
      const recurs = previous && (previous.pinned || reference || pairFollow || adjustment || single || (wantsExample && !parsed.length) || (!parsed.length && continuation.test(query)) ||
        previous.compound && /^(?:where (?:do|does|are)|how (?:should|do) i|why (?:is|do|does)|how about)\b/i.test(query) ||
        /^(?:那|如果|它|这种|上面|what about|what if|and |how about|how much|how can i debug|does (?:it|that)|can (?:it|that|i ))/i.test(query) || /呢[?？]?$|\b(?:that|them|instead|afterwards)\b/i.test(query));
      const shared = current.some(term => term.forms.some(form => prior.includes(form)));
      const nearby = current.some(term => term.hits.some(hit => priorNotes.includes(hit.row.note)));
      const fragment = clean(query).replace(/[?？!.。]+$/, "").length <= 12 && nearby && !comparing &&
        (/哪里|哪儿|在哪/.test(query) || !current.some(term => term.topic && !priorNotes.some(note => term.topics.has(note))));
      const shift = single && current.some(term => term.topic && !priorNotes.some(note => term.topics.has(note)) &&
        (term.key.includes(" ") && amount.test(query) || !priorNotes.some(note => term.hits.some(hit => hit.row.note === note))));
      const sameTopic = previous && !hint?.exact && (!shift || previous.pinned) && (diagnosing || recurs || fragment || shared && !comparing && (previous.compound || current.length <= 2)) &&
        (previous.pinned || reference || adjustment || diagnosing || !current.length || nearby || shared);
      if (sameTopic && previous.compound) context.sort((left, right) => Number(right.topic) - Number(left.topic));
      const carry = sameTopic ? context.slice(0, 6) : [];
      const terms = current.concat(carry);
      const repeated = sameTopic && curated?.parts.every(part => previous.parts.some(prior => prior.text === part.text));
      const namesCovered = !previous?.compound || current.filter(term => term.topic).every(term =>
        curated?.parts.some(part => matches(clean([part.text, part.label, ...part.terms].join(" ")), term)));
      if (curated && namesCovered && !previous?.pinned && !origin && !repeated && !(sameTopic && amount.test(query) && !curated.parts.some(part => quantity.test(part.text)))) {
        const known = clean(curated.parts.map(part => [part.text, part.label, part.note.title, ...part.terms, ...part.context].join(" ")).join(" "));
        if ((!hint || curated.parts.some(part => part.note === hint.note)) &&
            current.every(term => matches(known, term) || curated.parts.some(part => part.context.some(cue => term.key.includes(cue)))) && !parsed.some(term =>
          /^[a-z]/.test(term.key) && !lookup(term).hits.length && !matches(known, term))) {
          const subject = current.filter(term => matches(known, term)).map(term => term.key);
          return {...curated, compound:Boolean(sameTopic && previous.compound),
            subject:[...new Set([...subject, ...curated.parts.flatMap(part => part.terms.slice(0, 1)), ...prior.filter(key => contains(known,key))])]};
        }
      }
      if (!terms.length || (!current.length && (!recurs || parsed.length))) {
        return origin ? {parts: [], origin, excerpts: true, terms: []} : null;
      }
      if (recurs && !sameTopic && !hint && !current.some(term => term.topic || /^[a-z]/.test(term.key))) return null;
      if (!hint && !sameTopic && parsed.some(term => /^[㐀-鿿]{3,}$/.test(term.key) &&
          !knownTerms.some(other => other.key === term.key)) && current.length === 1 && !current[0].topic) return null;
      if (!hint && parsed.some(term => /^[a-z]/.test(term.key) && !lookup(term).hits.length) && (comparing || current.length < 2)) return null;
      const namedTerms = terms.filter(term => term.topic);
      const specific = namedTerms.filter(term => term.topics.size <= 4 && term.hits.length < rows.length * .12);
      const acronyms = (query.match(/[A-Za-z0-9]+/g) || []).filter(word => /[A-Z][a-z]*[A-Z\d]/.test(word)).map(clean);
      const identifiers = namedTerms.filter(term => acronyms.includes(term.key) || term.key.includes(" ") ||
        [...term.topics].some(note => note.name.startsWith(term.key) && /^[a-z]/.test(term.key)));
      const topics = identifiers.length >= 2 ? identifiers : specific.length ? specific : namedTerms;
      const used = new Set(sameTopic ? previous.seen || previous.parts.map(part => part.text) : []);
      const compound = single || Boolean(sameTopic && (previous.compound || adjustment));
      const contextQuery = {terms, topics, current, priorNotes, carry, sameTopic, recurs, comparing, identifiers, wantsExample, acronyms, previous, used, hint, diagnosing, single, compound,
        implicit: compound && !single && /^(?:哪个|哪一个|两者|which\b)/i.test(query), pairFollow, adjustment,
        intent: compound && intentPattern(query),
        anchors: !compound ? [] : current.filter(term => acronyms.includes(term.key) || term.key.includes(" ") || term.hits.length < rows.length / 24),
        focus: carry.filter(term => previous?.focus?.includes(term.key)),
        equal: sameTopic && (equal.test(query) || (!current.length && previous.equal)),
        amount: (sameTopic || single) && (amount.test(query) || (sameTopic && !current.length && previous.amount)),
        scale: hint?.exact && current.find(term => /^\d+(\.\d+)?b$/.test(term.key))?.key,
        numbers: [...new Set(query.match(/\d+\.\d+|\d{2,}%?/g))], reason: /为什么|怎么|如何|\b(?:why|how)\b/i.test(query)};
      const pool = rankPassages(contextQuery);
      const parts = selectSources(pool, contextQuery);
      if (!parts) return origin ? {parts: [], origin, excerpts: true, terms: current.map(term => term.key)} : null;
      if (!single && parts.length === 1 && !comparing && !wantsExample && !previous && !hint) {
        const branch = followReference(parts[0], terms, used);
        if (branch) parts.push(branch);
      }
      if (sameTopic && priorNotes.length > 1 && parts.every(part => priorNotes.includes(part.note))) {
        parts.sort((left, right) => priorNotes.indexOf(left.note) - priorNotes.indexOf(right.note));
      }
      const subject = [...new Set([...topics, ...current, ...carry])].filter(term =>
        !compound || parts.some(part => part.support.has(term) || matches(clean(part.text), term))).slice(0, 10).map(term => term.key);
      const seen = [...used, ...parts.map(part => part.text)].slice(-18);
      const contrast = comparing && parts.length > 1;
      const distinct = parts.map(part => topics.find(term => term.topics.has(part.note)));
      const parallel = distinct.every(Boolean) && new Set(distinct).size === parts.length;
      const separate = parallel && parts.length > 1 && !parts.some(part => distinct.every(term => matches(clean(part.text), term)));
      return {parts: parts.map(({note, anchor, label, text, bridge}, index) => {
          const name = parallel && parts.length > 1 && distinct[index].key;
          const title = name && note.t.match(/[a-z0-9-]+|[㐀-鿿]+/ig)?.find(word => clean(word) === name);
          return {note, anchor, label, text, bridge, title};
        }),
        subject, seen, origin, compound, equal: contextQuery.equal, amount: contextQuery.amount,
        focus: current.length ? current.filter(term => subject.includes(term.key)).map(term => term.key) : previous?.focus,
        terms: subject, excerpts: true, contrast, separate};
    }
    function rankPassages(request) {
      const {terms, topics, current, priorNotes, carry, sameTopic, recurs, wantsExample, previous, used, hint} = request;
      const directTopic = current.some(term => topics.includes(term));
      const focus = sameTopic && (!directTopic || recurs) && priorNotes.some(note =>
        current.some(term => term.hits.some(hit => hit.row.note === note && (hit.body || hit.head))));
      const scores = new Map();
      for (const term of terms) {
        const weight = term.weight * (current.length && carry.includes(term) ? .55 : 1);
        for (const {row, title, head, body} of term.hits) {
          let hit = scores.get(row);
          if (!hit) {
            hit = {...row, score: 0, body: 0, heading: false, titled: [], direct: 0, anchored: false};
            scores.set(row, hit);
          }
          hit.score += weight * ((title ? 1.7 : 0) + (head ? 1.15 : 0) + (body ? 1 : 0));
          if (term.topics.has(row.note) && topics.includes(term)) hit.anchored = true;
          if (title || head) hit.titled.push(term);
          if (head) hit.heading = true;
          if (body) hit.body++;
          if (current.includes(term)) hit.direct++;
        }
      }
      const ranked = [];
      for (const hit of scores.values()) {
        if ((!hit.body && !hit.heading && !hit.anchored && !wantsExample) || (current.length && !hit.direct)) continue;
        if (request.diagnosing && !priorNotes.includes(hit.note) && !priorNotes.some(note => linked(note, hit.note))) continue;
        const inContext = priorNotes.includes(hit.note);
        if (request.adjustment && !inContext && !carry.some(term => matches(hit.section.prose, term) && term.forms.length > 1)) continue;
        if ((previous?.pinned || request.pairFollow) && sameTopic && !inContext) continue;
        if (sameTopic && request.amount && !request.single && !inContext &&
            !carry.some(term => matches(hit.section.head, term) || matches(hit.note.title, term))) continue;
        if (sameTopic && request.single && !inContext && !hit.anchored && !hit.heading &&
            !carry.some(term => matches(hit.section.prose, term))) continue;
        if (focus && !inContext && !request.diagnosing && !hit.anchored && !hit.heading &&
            !(request.amount && carry.length >= 2 && carry.every(term => matches(hit.section.prose, term))) &&
            !(request.compound && carry.some(term => matches(hit.section.prose, term)) && current.some(term => matches(hit.section.prose, term)))) continue;
        if (request.diagnosing && !current.some(term => matches(hit.section.head, term) || matches(hit.section.prose, term))) continue;
        if (request.anchors.length) {
          const count = request.anchors.filter(term => matches(hit.section.prose, term)).length;
          hit.score += count * 4;
          if (!count && request.anchors.some(term => /^[a-z]/.test(term.key)) && !hit.anchored) hit.score *= .45;
        }
        if (sameTopic && current.length) {
          if (request.diagnosing && current.some(term => matches(hit.section.head, term))) hit.score += 15;
          if (request.amount && carry.length && carry.every(term => matches(hit.section.prose, term))) hit.score += 10;
        }
        if (hit.anchored) hit.score += 3;
        if (request.single && current.some(term => term.topics.has(hit.note))) hit.score += 8;
        if (request.single && current.some(term => hit.note.name.startsWith(term.key))) hit.score += 8;
        if (request.pairFollow && priorNotes.every(note => carry.some(term => term.topics.has(note) && matches(hit.section.prose, term)))) hit.score += 12;
        if (request.single && request.amount && current.some(term => term.key.includes(" ") && matches(hit.note.title, term))) hit.score += 16;
        if ((request.compound || previous?.pinned) && inContext && previous.parts.some(part => part.note === hit.note && part.anchor === hit.section.anchor)) hit.score += request.single ? 10 : 5;
        if (request.single && carry.some(term => matches(hit.section.prose, term))) hit.score += 6;
        if (sameTopic && !current.length) {
          if (!priorNotes.includes(hit.note) && !request.focus.some(term => matches(hit.section.head, term) &&
              priorNotes.some(note => linked(note, hit.note)))) continue;
          if (request.focus.some(term => matches(hit.section.head, term))) hit.score += 21;
          else if (request.focus.some(term => matches(hit.section.prose, term))) hit.score += 5;
          if (previous.parts.some(part => part.note === hit.note && part.anchor === hit.section.anchor)) hit.score += request.compound && wantsExample ? 20 : 4;
        }
        if (sameTopic && inContext) hit.score *= request.compound && current.length ? 1.25 : 1.55;
        else if (sameTopic && priorNotes.some(note => linked(note, hit.note))) hit.score *= 1.15;
        if (hint && hint.note === hit.note) hit.score = hit.score * (hint.section === hit.section ? 3 : 2.25) + 6;
        if (hint?.exact && hit.note !== hint.note) {
          const folder = hint.note.u.slice(0, hint.note.u.lastIndexOf("/") + 1);
          if (linked(hint.note, hit.note) || (folder.split("/").length > 2 && hit.note.u.startsWith(folder))) hit.score *= 1.25;
          else if (selfCheck.test(hint.section.heading)) hit.score *= .5;
        }
        if (!hit.section.anchor && !hit.anchored) hit.score *= .84;
        ranked.push(hit);
      }
      ranked.sort((left, right) => right.score - left.score);
      return ranked.slice(0, 36).map(row => excerpt(row, terms, wantsExample, used, sameTopic ? current : [], request)).filter(Boolean);
    }

    function selectSources(pool, {terms, topics, current, priorNotes, sameTopic, comparing, identifiers, acronyms, previous, hint, wantsExample, compound, equal: tied}) {
      if (!pool.length) return null;
      if (!hint && !sameTopic && !topics.length && !pool.some(part =>
        part.support.size >= Math.min(2, current.length) && (part.support.size === current.length ||
          current.some(term => matches(clean(part.label), term) || matches(part.note.title, term))))) return null;
      const needed = current.filter(term => acronyms.includes(term.key) && term.hits.length < rows.length / 8);
      if (needed.length && !hint && !comparing && !sameTopic && pool.some(part => needed.every(term => part.support.has(term)))) {
        for (const part of pool) if (needed.every(term => part.support.has(term))) part.score *= 1.5;
      }
      if (!hint && current.length > 1 && !comparing && !sameTopic && !pool.some(part =>
        part.support.size >= 2 || topics.some(term => term.topics.has(part.note)))) return null;
      const parts = [], covered = new Set();
      if (compound && !hint && !wantsExample && current.length > 1) {
        const explicit = current.filter(term => term.key.includes(" ") || acronyms.includes(term.key));
        for (const term of explicit) {
          if (pool.some(part => part.support.has(term))) {
            for (const part of pool) if (!part.support.has(term)) part.score *= .5;
          }
        }
      }
      const joint = comparing && !sameTopic && !hint && current.length >= 2 &&
        pool.find(part => current.every(term => part.mentions.includes(term)) && topics.some(term => term.topics.has(part.note)));
      if (joint && topics.length < 2) return [joint];
      if (topics.length > 1 && (comparing || identifiers.length >= 2) && !sameTopic && !hint) {
        for (const topic of topics.slice(0, 3)) {
          const candidates = pool.filter(part => topic.topics.has(part.note) && !parts.some(last => last.note === part.note));
          const value = part => part.score + (part.mentions.includes(topic) ? 8 : 0) +
            (matches(clean(part.label), topic) ? 2 : 0) + part.mentions.filter(term => topics.includes(term)).length * 4;
          const best = candidates.sort((left, right) => value(right) - value(left))[0];
          if (best) parts.push(best);
        }
        if (parts.length < 2) parts.length = 0;
      }
      const named = parts => topics.filter(term => parts.some(part => term.topics.has(part.note)));
      const limit = parts.length || (wantsExample || (sameTopic && (!current.length || tied || current.length > 1 && !comparing)) ? 1 : 2);
      while (parts.length < limit) {
        let best, score = 0;
        for (const part of pool) {
          if (parts.some(last => last.note === part.note || last.text === part.text)) continue;
          const extra = current.filter(term => part.support.has(term) && !covered.has(term));
          const newSubject = named([part]).filter(term => !named(parts).includes(term));
          const related = parts.some(last => linked(last.note, part.note));
          if (parts.length) {
            if (compound && sameTopic && !comparing && !previous.separate) continue;
            if (comparing && !sameTopic && !hint && needed.length && !needed.some(term => part.support.has(term))) continue;
            if (sameTopic && !comparing && !extra.length && !previous.separate && new Set(priorNotes).size < 2) continue;
            if (!hint && current.length > 1 && !newSubject.length && !part.mentions.some(term => extra.includes(term))) continue;
            if (!hint && current.length > 1 && current.every(term => parts[0].mentions.includes(term))) continue;
            if (!part.mentions.length || (!newSubject.length && (!related || (topics.length > 1 && !sameTopic)))) continue;
            const shared = part.mentions.some(term => covered.has(term));
            if (hint?.exact) {
              const specific = part.mentions.filter(term => term.weight >= 2.4 || term.key.includes(" "));
              if (!related || !specific.some(term => parts[0].mentions.includes(term)) || !specific.some(term => extra.includes(term)) ||
                  ![parts[0].note, part.note].includes(hint.note)) continue;
            }
            if (sameTopic && !part.mentions.some(term => current.includes(term))) continue;
            if (sameTopic && !priorNotes.includes(part.note) && !part.mentions.some(term => !current.includes(term))) continue;
            if (!sameTopic && !comparing && !related && !shared) continue;
            if (!sameTopic && terms.length > 1 && part.support.size < 2 && !comparing && !extra.some(term => term.topic && term.key.length >= 4)) continue;
            if (topics.length && !topics.some(term => part.support.has(term)) && !priorNotes.includes(part.note)) continue;
          }
          const value = compound && wantsExample ? part.score : hint?.exact ? part.score + part.mentions.length * 2 + (part.note === hint.note ? 6 : 0) :
            part.score + (related ? 3 : 0) + newSubject.length * 4 + extra.reduce((sum, term) => sum + term.weight, 0);
          if (value > score) { score = value; best = part; }
        }
        if (!best || (parts.length && best.score < parts[0].score * (sameTopic ? .55 : .26))) break;
        parts.push(best);
        best.support.forEach(term => covered.add(term));
      }
      if (!parts.length) return null;
      if (needed.some(term => !parts.some(part => part.support.has(term))) && !parts.some(part => part.note === hint?.note) && !hint?.exact) return null;
      if (current.length === 1 && !previous && parts[0].mentions.length === 0) {
        const intro = pool.find(part => part.note === parts[0].note && part.mentions.length && part.score >= parts[0].score * .75);
        if (intro) parts[0] = intro;
      }
      return parts;
    }

    function followReference(first, terms, used) {
      const target = clean(first.text);
      const related = notes.filter(note => linked(first.note, note));
      if (!related.length) return null;
      const words = first.text.match(/\b[A-Z][A-Za-z0-9-]{1,}\b/g) || [];
      const keys = new Set([...words.map(clean), ...[...aliases.keys()].filter(key => contains(target, key))]);
      for (const key of [...keys].slice(0, 10)) {
        if (ignored.has(key) || terms.some(term => term.forms.includes(key))) continue;
        const candidate = {key, forms: aliases.get(key) || [key]};
        if (!related.some(note => matches(note.name, candidate))) continue;
        const term = lookup(candidate);
        const branch = term.hits.filter(hit => related.includes(hit.row.note) && term.topics.has(hit.row.note) && hit.body)
          .map(hit => excerpt({...hit.row, score: hit.head ? 2 : 0, titled: [term]}, [term], false, used, [term]))
          .filter(part => part && part.text !== first.text && part.mentions.includes(term))
          .sort((left, right) => right.score - left.score)[0];
        if (branch) return {...branch, bridge: words.find(word => clean(word) === key) || key};
      }
      return null;
    }

    return retrieve;
  }

  if (typeof module !== "undefined" && module.exports) module.exports = {create, indexQuestions};
  else window.NotePassages = {create, indexQuestions};
})();
