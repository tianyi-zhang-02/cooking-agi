(function () {
  "use strict";

  function normalize(value) {
    return String(value || "").normalize("NFKC").toLowerCase().trim();
  }

  function safePath(value) {
    return typeof value === "string" && /^(?:[a-zA-Z0-9_-]+\/)*[a-zA-Z0-9_-]+(?:\.zh)?\.html$/.test(value);
  }

  // the form a query and the notes are compared in: hyphens, slashes and underscores read as
  // spaces ("kv-cache" finds "KV cache"), and a Latin word glued to Chinese stands apart ("kv缓存")
  function fold(value) {
    return normalize(value).replace(/[-_/·・]+/g, " ")
      .replace(/([a-z0-9])(?=[㐀-鿿])|([㐀-鿿])(?=[a-z0-9])/g, "$1$2 ")
      .replace(/\s+/g, " ").trim();
  }

  // the next place term occurs in text from position from; a Latin term only where a word
  // starts, so "lora" is not found inside "exploration" or "rope" inside "property"
  function find(text, term, from) {
    var latin = /^[a-z0-9]/.test(term), at = text.indexOf(term, from);
    while (latin && at > 0 && /[a-z0-9]/.test(text[at - 1])) at = text.indexOf(term, at + 1);
    return at;
  }

  function has(text, term) { return find(text, term, 0) >= 0; }

  // the same text with its spaces taken out, so "flash attention" meets "FlashAttention" and "kvcache" meets "KV cache"
  function tight(value) { return value.replace(/\s+/g, ""); }

  function count(text, term, cap) {
    var found = 0, at = find(text, term, 0);
    while (at >= 0 && found < cap) { found++; at = find(text, term, at + term.length); }
    return found;
  }

  function isSection(section) {
    return Array.isArray(section) && section.length === 4 &&
      section.every(function (value) { return typeof value === "string"; });
  }

  // Each note arrives cut at its headings: [anchor, heading, prose, code].
  function prepareIndex(items) {
    if (!Array.isArray(items)) throw new Error("Invalid search index");
    return items.filter(function (item) {
      return item && safePath(item.u) && ["zh", "en"].includes(item.l) &&
        [item.t, item.s].every(function (value) { return typeof value === "string"; }) &&
        Array.isArray(item.h);
    }).map(function (item) {
      var title = fold(item.t + " " + (typeof item.a === "string" ? item.a : ""));
      var checks = new Map();
      var sections = item.h.filter(isSection).filter(function (section) {
        if (!/^practice-note-[a-z0-9]+$/.test(section[0])) return true;
        checks.set(fold(section[1]).replace(/\?$/, ""), section);
        return false;
      });
      return { u: item.u, t: item.t, s: item.s, l: item.l, d: typeof item.d === "string" ? item.d : "",
        practice: typeof item.p === "string" && /^[a-z0-9-]+$/.test(item.p) ? item.p : "",
        links: Array.isArray(item.links) ? item.links.filter(safePath) : [],
        labs: Array.isArray(item.labs) ? item.labs.filter(pair => Array.isArray(pair) &&
          /^(?:step|sketch)-[a-z0-9-]+$/.test(pair[0]) && typeof pair[1] === "string") : [],
        glossary: Array.isArray(item.glossary) ? item.glossary.filter(function (pair) {
          return Array.isArray(pair) && pair.length === 2 && pair.every(function (word) { return typeof word === "string"; });
        }) : [],
        connections: Array.isArray(item.connections) ? item.connections : [],
        asked: Array.isArray(item.asked) ? item.asked.filter(function (row) {
          return Array.isArray(row) && row.length === 7 && row.every(function (cell) { return typeof cell === "string"; }) && row[0] && row[2];
        }) : [],
        // where the note sits in reading order, and whether it is a deep dive under a core note
        o: typeof item.o === "number" ? item.o : 10000, x: item.x === 1,
        // the other language's title too, so an English term finds the Chinese note
        title: title, name: fold(item.t), section: fold(item.s),
        checks: checks,
        sections: sections.map(function (section) {
          return { anchor: section[0], heading: section[1], text: section[2],
            head: fold(section[1]), prose: fold(section[2]), body: fold(section[2] + " " + section[3]) };
        }) };
    });
  }

  function rankNotes(items, query, language, allLanguages) {
    var phrase = fold(query);
    if (!phrase) return [];
    var terms = [...new Set(phrase.split(" "))];
    var close = tight(phrase);
    var compact = /^[a-z0-9㐀-鿿]{3,64}$/.test(close) ? new RegExp(
      (/^[a-z0-9]/.test(close) ? "(?:^|[^a-z0-9])" : "") + [...close].join(" *") +
      (/[a-z0-9]$/.test(close) ? "(?![a-z0-9])" : "")) : null;
    var named = function (item) { return compact && compact.test(item.title); };
    return items.filter(function (item) {
      return (allLanguages || item.l === language) && (named(item) || terms.every(function (term) {
        return has(item.title, term) || has(item.section, term) || item.sections.some(function (section) {
          return has(section.head, term) || has(section.body, term);
        });
      }));
    }).map(function (item) {
      var inTitle = has(item.title, phrase) || named(item);
      var aboutIt = inTitle || terms.every(function (term) { return has(item.title, term); });
      var score = inTitle ? 80 : 0;
      if (item.name === phrase) score += 80;
      // a note named for the query ("KV cache：…", "LoRA 与 QLoRA") comes before one that mentions it
      if (item.name.indexOf(phrase) === 0 || (compact && item.name.search(compact) === 0)) score += 16;
      // the title decides; how often the body repeats a word only separates notes that tie on it
      terms.forEach(function (term) {
        score += has(item.title, term) || inTitle ? 24 : has(item.section, term) ? 8 : 1;
        // a heading about the word counts only when the title is not already about it
        if (!inTitle && item.sections.some(function (section) { return section.anchor && has(section.head, term); })) score += 6;
      });
      // the section that matched best: a heading counts most, then how often the words appear there
      var best = null, bestPoints = 0;
      var frequencies = terms.map(function () { return 0; });
      item.sections.forEach(function (section) {
        var points = 0, every = true;
        terms.forEach(function (term, index) {
          var inHeading = has(section.head, term), inBody = count(section.body, term, 6);
          frequencies[index] = Math.min(6, frequencies[index] + inBody);
          points += (inHeading ? 10 : 0) + inBody;
          every = every && (inHeading || inBody > 0);
        });
        if (every) points += 5;
        if (points > bestPoints) { best = section; bestPoints = points; }
      });
      frequencies.forEach(function (frequency) { score += frequency; });
      // a note about the query opens at the top; otherwise at the section that matched
      var open = best && best.anchor && !aboutIt ? best : null;
      // a deep dive after the core notes that match as well: a title match (80+) still beats any body mention
      if (item.x) score -= 20;
      var preview = (best && best.text) || (item.sections.find(function (section) { return section.text; }) || { text: "" }).text;
      return { score: score, order: item.o, hit: { u: item.u, t: item.t, s: item.s, l: item.l, d: item.d, deep: item.x, titleMatch: aboutIt,
        anchor: open ? open.anchor : "", heading: open ? open.heading : "", preview: preview } };
    }).sort(function (left, right) {
      return right.score - left.score || (right.hit.l === language) - (left.hit.l === language) ||
        left.order - right.order || left.hit.t.localeCompare(right.hit.t, language);
    }).map(function (ranked) { return ranked.hit; });
  }

  // the words of a query worth marking in a result: "by" and "the" are everywhere, so they count only on their own
  function telling(query) {
    var words = fold(query).split(" ").filter(Boolean);
    var kept = words.filter(function (word) { return !FILLER_EN.has(word); });
    return kept.length ? kept : words;
  }

  function excerpt(text, query) {
    var clean = text.replace(/\s+/g, " ").trim();
    var terms = telling(query).filter(function (word, index, all) { return all.length === 1 || !/^[a-z0-9]$/.test(word); });
    var positions = terms.map(function (term) { return clean.toLowerCase().indexOf(term); })
      .filter(function (position) { return position >= 0; });
    var start = Math.max(0, (positions.length ? Math.min(...positions) : 0) - 16);
    return (start ? "…" : "") + clean.slice(start, start + 90) + (clean.length > start + 90 ? "…" : "");
  }

  var comparison = /区别|差别|不同|对比|比较|异同|怎么选|\b(?:compare|comparison|versus|vs|differences?|differ)\b/i;
  var examples = /算例|例子|举例|举个例|手算|\b(?:examples?|worked|walkthrough)\b/i;
  var practice = /自测|练习题|考考我|\b(?:quiz|self[- ]check|practice questions?)\b/i;
  var question = /[?？]|怎么|怎样|如何|什么|为何|为什么|想学|想知道|解释|介绍|说说|讲一下|入门|讲讲|从哪|原理|多少|多大|怎么办|有哪些|能否|能不能|是否|是不是|写出|说几个|^(?:how|why|where|which|what|when|explain|can|could|does|do|is|are|show me|tell me|help me|write|describe|derive|calculate|given)\b/i;

  function planQuery(query) {
    var raw = normalize(query);
    var compare = comparison.test(raw);
    var example = examples.test(raw);
    var quiz = practice.test(raw);
    if (!(question.test(raw) || compare || example || quiz)) return null;
    var clean = raw.replace(/[?!。，,：:、;；]+|\.(?=\s|$)/g, compare ? "," : " ")
      .replace(/(?:给我|举个|举一?个|来个|一个|请问|讲讲|解释一下|从哪里?开始|怎么入门|怎么学|想学|入门|为什么|为何|怎么选|怎么办|怎么算|如何|怎么|怎样|可不可以|能不能|能否|有多大|多少|多大|有什么用|有什么|有啥|有何|是什么|什么是|工作原理|原理)/g, " ")
      .replace(/(?:区别|差别|不同|对比|比较|异同|算例|例子|举例|手算|自测题?|练习题|考考我)/g, " ")
      .replace(/\b(?:what(?:'s)?|is|are|does|do|when|which|why|how|where|can|you|i|me|my|help|explain|show|the|a|an|of|for|to|on|much|use|work|works|between|compare|comparison|differences?|differ|from|with|examples?|worked|walkthrough|quiz|self[- ]check|practice questions?|get started|start|learn)\b/g, " ")
      .replace(/(?:估算|计算|需要|占用|提高|提升|减少|加速推理|加速|节省)/g, " ")
      .replace(/召回率/g, " recall ")
      .replace(/(?:的|吗|呢|啊|了|能|会|请|要|用|该)(?=\s|,|$)|的(?=[㐀-鿿])/g, " ")
      .replace(/kv\s*缓存|键值缓存|key[ -]value cache/g, "kv cache")
      .replace(/\bfine[- ]tune\b/g, "fine tuning")
      .replace(/注意力机制/g, "注意力");
    var parts = clean.split(/\b(?:and|versus|vs|or)\b|[与和跟,]/).map(fold).filter(Boolean);
    if (!parts.length) return null;
    return { terms: parts.join(" "), compare: compare && parts.length > 1 ? parts.slice(0, 3) : [],
      example: example, quiz: quiz };
  }

  function names(text, phrase) {
    var at = find(text, phrase, 0);
    while (at >= 0 && /[a-z0-9]$/.test(phrase) && /[a-z0-9]/.test(text.charAt(at + phrase.length))) {
      at = find(text, phrase, at + phrase.length);
    }
    return at >= 0;
  }

  function sectionChoice(item, terms, example, exclude) {
    var best = null, score = -1;
    item.sections.forEach(function (section, position) {
      if (!section.anchor || !section.heading || !section.text || exclude.has(section.anchor)) return;
      var lead = section.body.slice(0, 180);
      var named = terms.filter(function (term) { return names(section.head, term); }).length;
      var covered = terms.filter(function (term) { return has(lead, term) || has(section.head, term); }).length;
      var exampleHeading = examples.test(section.head) || /先看|同一道|算一|输入|算几次|从一个|\b(?:inputs?|trace|step by step|same problem|calculate|numbers)\b/.test(section.head);
      if (example && !exampleHeading && !/例如|假设|比如|举个|suppose|for example|consider a/.test(lead)) return;
      if (!example && !covered) return;
      var points = named * 5 + covered * 3 + (covered === terms.length ? 6 : 0) -
        Math.min(position, 8) * .4 + (/^(?:一句话|in one line)/.test(lead) ? 3 : 0);
      if (example && exampleHeading) points += 10;
      if (example && /^(?:先看|从一个|start with|follow one|walk through)/.test(section.head)) points += 5;
      if (example && /手算|算例|比如|例如|假设|举例|for example|suppose|worked example/.test(section.head + " " + lead)) points += 4;
      if (points > score) { best = section; score = points; }
    });
    return best;
  }

  function searchNotes(items, query, language, allLanguages) {
    var requested = fold(query).replace(/\?$/, "");
    var bank = items.find(function (item) {
      return (item.l === language || allLanguages) && item.checks && item.checks.has(requested);
    });
    if (bank) {
      var check = bank.checks.get(requested);
      var direct = {u: bank.u, l: bank.l, t: bank.t, d: bank.d, s: bank.s, deep: false,
        anchor: check[0], heading: check[1], preview: "", titleMatch: false};
      return {terms: query, hits: [direct], steps: [], guide: "", partial: false};
    }
    var plan = planQuery(query);
    var terms = plan ? plan.terms : query;
    var hits = rankNotes(items, terms, language, allLanguages);
    var result = { terms: terms, hits: hits, steps: [], guide: "", partial: false };
    if (!plan) return result;
    var lookup = function (phrase) { return rankNotes(items, phrase, language, allLanguages); };
    var words = terms.split(" ");
    var detail = words;
    if (!plan.compare.length && words.length > 1 && !hits.some(function (hit) { return hit.titleMatch; })) {
      var concepts = terms.match(/[a-z][a-z0-9]*(?: cache| attention| learning| search| training| tuning| models?)?|[\u4e00-\u9fff]{2,}/g) || [];
      var focus = concepts.filter(function (part) {
        return part.length > 1 && !FILLER_EN.has(part) && items.some(function (item) { return (allLanguages || item.l === language) && names(item.title, part); });
      }).sort(function (left, right) { return right.length - left.length; })[0];
      if (focus) {
        var found = hits.find(function (hit) { return names(fold(hit.t), focus); }) ||
          lookup(focus).find(function (hit) { return hit.titleMatch; });
        if (found) {
          var source = items.find(function (item) { return item.u === found.u; });
          var rest = words.filter(function (word) { return !names(focus, word); });
          var related = rest.some(function (word) {
            return source.sections.some(function (section) { return has(section.head, word) || has(section.body, word); });
          });
          if (related || !hits.length) {
            result.partial = !hits.some(function (hit) { return hit.u === found.u; });
            result.hits = hits = [found].concat(hits.filter(function (hit) { return hit.u !== found.u; }));
            if (result.partial) result.terms = focus;
            detail = rest.length && related ? rest : focus.split(" ");
          }
        }
      }
    }
    if (plan.compare.length && !hits.length) {
      var separate = plan.compare.map(function (part) { return lookup(part)[0]; }).filter(Boolean);
      if (separate.length) {
        result.guide = "separate";
        result.partial = separate.length < plan.compare.length;
        result.hits = Array.from(new Map(separate.map(function (hit) { return [hit.u, hit]; })).values());
      }
      return result;
    }
    if (!hits.length) {
      result.hits = lookup(query);
      result.terms = query;
      return result;
    }
    var first = hits[0];
    var note = items.find(function (item) { return item.u === first.u; });
    var used = new Set();
    var overview = first.titleMatch && (result.partial || words.every(function (word) { return has(note.title, word); }));
    var section = sectionChoice(note, detail, plan.example, used);
    if (!plan.compare.length && !first.titleMatch && !words.some(function (word) {
      return names(note.title, word) || note.sections.some(function (entry) { return names(entry.head, word); });
    })) result.partial = true;
    if (overview && !plan.example) {
      first.anchor = "";
      first.heading = "";
      if (!first.d && note.sections.length) first.preview = note.sections[0].text;
    } else if (section) {
      first.anchor = section.anchor;
      first.heading = section.heading;
      first.preview = section.text;
      used.add(section.anchor);
    }
    result.guide = plan.compare.length ? "compare" : "start";
    plan.compare.forEach(function (part) {
      var branch = note.sections.find(function (entry) {
        return entry.anchor && !used.has(entry.anchor) && names(entry.head, part);
      });
      if (branch) {
        used.add(branch.anchor);
        result.steps.push({u: note.u, l: note.l, anchor: branch.anchor, t: branch.heading});
      } else {
        var other = lookup(part).find(function (hit) {
          return hit.titleMatch && names(fold(hit.t), part) && hit.u !== first.u && hit.l === first.l;
        });
        if (other && !result.steps.some(function (step) { return step.u === other.u; })) {
          result.steps.push(other);
          result.hits = result.hits.filter(function (hit) { return hit.u !== other.u; });
        }
      }
    });
    if (overview && !plan.compare.length && !plan.example && !plan.quiz) {
      var worked = sectionChoice(note, words, true, used);
      if (worked) result.steps.push({u: note.u, l: note.l, anchor: worked.anchor, t: worked.heading, example: true});
    }
    if (note.practice && !result.partial) {
      var test = {u: note.l === "zh" ? "learn/self-check.zh.html" : "learn/self-check.html",
        l: note.l, anchor: "practice-" + note.practice, quiz: note.practice.startsWith("note-") ? "note" : "topic",
        t: note.practice.startsWith("note-") ? note.t : note.s.split(" · ")[0] || note.t };
      if (plan.quiz) {
        result.steps.unshift(test);
        result.selectQuiz = true;
      }
      else result.steps.push(test);
    }
    return result;
  }

  function searchSections(note, query) {
    var plan = planQuery(query);
    var words = fold(plan ? plan.terms : query).split(" ").filter(Boolean);
    var detail = words.filter(function (word) { return !names(note.title, word); });
    if (detail.length) words = detail;
    var hits = note.sections.filter(function (section) {
      return section.anchor && section.heading && words.every(function (word) {
        return has(section.head, word) || has(section.body, word);
      });
    }).map(function (section) {
      return {u: note.u, l: note.l, t: section.heading, anchor: section.anchor, preview: section.text,
        titleMatch: words.every(function (word) { return has(section.head, word); })};
    });
    return {hits: hits, terms: words.join(" "), steps: []};
  }

  function evidence(items, language) {
    var graph = new Map();
    items.forEach(function (item) {
      if (item.l !== language) return;
      item.connections.forEach(function (fact) {
        if (!fact || !Array.isArray(fact.terms) || !Array.isArray(fact.context) || !Array.isArray(fact.next) ||
            ![fact.id, fact.anchor, fact.label, fact.text, fact.prompt].every(function (value) { return typeof value === "string" && value; })) return;
        graph.set(fact.id, { ...fact, note: item, family: fact.id.split("_")[0] });
      });
    });
    return graph;
  }

  function connect(graph, query, previous, selected) {
    var text = fold(query);
    var matches = function (term) { return names(text, term); };
    var facts = Array.from(graph.values());
    var matching = facts.flatMap(function (fact) {
      return fact.terms.filter(matches).map(function (term) { return {term: term, fact: fact}; });
    });
    var explicit = [...new Set(matching.filter(function (hit) {
      return !matching.some(function (other) { return other.term !== hit.term && names(other.term, hit.term); });
    }).map(function (hit) { return hit.fact; }))];
    var focus = graph.get(selected) || explicit[0] || previous?.parts[0];
    if (!focus?.family) return null;
    if (comparison.test(query) && !previous && !selected) {
      var plan = planQuery(query);
      if (plan && plan.compare.some(function (part) {
        return !explicit.some(function (fact) { return fact.terms.some(function (term) { return names(part, term); }); });
      })) return null;
    }
    // a woven answer can follow a fact with plain passages, which have no place in the graph
    var prior = previous && previous.parts[0]?.family === focus.family ?
      previous.parts.filter(function (part) { return part.family; }) : [];
    if (explicit.some(function (fact) { return fact.family !== focus.family; })) {
      return comparison.test(query) && explicit.length <= 3 ? {parts: explicit, contrast: true} : null;
    }
    var adjacent = function (parts) {
      return [...new Set(parts.flatMap(function (fact) { return fact.next.map(function (key) { return graph.get(key); }); }))].filter(Boolean);
    };
    var roots = explicit.concat(prior);
    var neighbors = adjacent(roots);
    var related = [...new Set(roots.concat(neighbors, examples.test(query) ? [] : adjacent(neighbors)))];
    var detail = related.find(function (fact) { return fact.context.some(matches); });
    if (explicit.length > 1 && !explicit.every(function (fact) {
      return fact === focus || focus.next.includes(fact.id) || fact.next.includes(focus.id) ||
        focus.next.some(function (key) { return fact.next.includes(key); });
    })) return null;
    var main = graph.get(selected) || detail || explicit[0];
    if (!main) return null;
    var parts = [main];
    if (!selected && explicit.length > 1) {
      explicit.forEach(function (fact) { if (!parts.includes(fact) && parts.length < 3) parts.push(fact); });
    }
    var next = adjacent(parts);
    if (parts.length === 1) {
      if (next.length && (!prior.length || !next[0].terms.length)) parts.push(next[0]);
    } else if (parts.length === 2 && parts[0].note === parts[1].note) {
      var contrast = adjacent(parts.slice().reverse()).find(function (fact) { return fact.note !== main.note; });
      if (contrast) parts.push(contrast);
    }
    var prompts = adjacent(parts).filter(function (fact) { return !parts.includes(fact); });
    return {parts: parts, suggestion: prompts.find(function (fact) {
      return !prior.some(function (last) { return last.id === fact.id; });
    }) || prompts[0]};
  }

  const passages = typeof module !== "undefined" && module.exports ? require("./search-passages.js") : window.NotePassages;
  const readers = new WeakMap();

  // ------------------------------------------------------------------ questions the notes already answer
  // A reader's question is first compared with the questions the notes answer outright (build.py asked_answers).
  // Two questions are the same one when they name the same things and share most of their weighted words; anything
  // less goes on to the passage search below. Passage search alone follows loose words ("limit", "why") off topic.
  const SAME_QUESTION = 0.62;
  const AMOUNT = /多少|几倍|多大|多久|how (?:much|many|long|large|big)|number of|count/i;
  const askedBanks = new WeakMap();
  const FILLER_ZH = /为什么|为何|怎么样|怎么|怎样|如何|什么时候|什么|哪些|哪里|哪个|哪|是不是|到底|究竟|其实|一般|通常|常见|请问|解释一下|讲讲|说说|分别|可以|能不能|能否|需要|应该|还要|还是|还|会|能|要|吗|呢|了|的|地|得|是|有|把|被|让|给|在|和|与|跟|或|也|都|就|又|才|它|他们|这|那|一个|用|做|来|去|对|从|到/g;
  const FILLER_EN = new Set(("a an the is are was were be been do does did can could should would will may might must to of in on at for from by with " +
    "and or but if then than as it its this that these those you your i we they what why how when where which who whose not no so " +
    "about between into over under up out off each other their there here just really actually exactly please explain describe tell me").split(" "));
  const SAME_WORD = {differs: "differ", difference: "differ", differences: "differ", different: "differ", saves: "save", saving: "save", saved: "save",
    uses: "use", used: "use", using: "use", needs: "need", needed: "need", weights: "weight", models: "model", matrices: "matrix", gradients: "gradient",
    experts: "expert", scores: "score", tokens: "token", answers: "answer", parameters: "parameter", params: "parameter", param: "parameter",
    routers: "router", reduce: "save", reduces: "save", reducing: "save", vs: "differ", versus: "differ", compare: "differ", rerankers: "rerank", reranker: "rerank", encoding: "encode", encodes: "encode", encoded: "encode", clipping: "clip", clips: "clip", masked: "mask", masking: "mask", masks: "mask", means: "mean", regularisation: "regularization", transformers: "transformer", agents: "agent", workflows: "workflow", judges: "judge", causes: "cause", divided: "divide", dividing: "divide", scaling: "scale", scaled: "scale", solves: "solve", helps: "help", reranking: "rerank",
    vanishing: "vanish", exploding: "explode", limits: "limit", limited: "limit", learns: "learn", works: "work", stores: "store", stored: "store",
    postnorm: "post norm", prenorm: "pre norm", bn: "batchnorm", batchnormalization: "batchnorm", residuals: "residual", connections: "connection", biases: "bias"};

  // terms a Chinese question may write either way
  const EITHER_WAY = [[/(?:self[- ]?)?attention|自注意力/g, "注意力"], [/dot[- ]product/g, "点积"], [/cross[- ]entropy/g, "交叉熵"],
    [/perplexity/g, "困惑度"], [/rerank(?:er|ing)?/g, "重排"], [/\bbn\b/g, "batchnorm"], [/求导|导数/g, "梯度"], [/减少|降低|节省/g, "省"], [/算法|原理/g, " "]];

  function questionWords(text, terms) {
    let plain = text.normalize("NFKC").toLowerCase().replace(/[−–—]/g, "-").replace(/根号\s*/g, "√");
    if (/[㐀-鿿]/.test(plain)) for (const [written, one] of EITHER_WAY) plain = plain.replace(written, " " + one + " ");
    const named = new Set(), words = new Set();
    // a term both questions must share: any Latin word inside Chinese, and in English a word written like a name (LoRA, KV, top-k)
    const chinese = /[㐀-鿿]/.test(plain);
    const written = new Set((text.normalize("NFKC").match(/[A-Za-z0-9]*[A-Z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*|[A-Za-z]+\d+[A-Za-z0-9]*/g) || []).map(word => word.toLowerCase()));
    for (const [raw] of plain.matchAll(/[a-z0-9]+(?:\+[a-z0-9]+)*/g)) {
      if (FILLER_EN.has(raw)) continue;
      for (const word of (SAME_WORD[raw] || raw).split(" ")) { words.add(word); if (!/^\d+$/.test(word) && (chinese || written.has(raw) || terms?.has(word))) named.add(word); }
    }
    for (const run of plain.replace(FILLER_ZH, " ").match(/[㐀-鿿]+/g) || []) {
      if (run.length === 1) words.add(run);
      for (let at = 0; at + 1 < run.length; at += 1) words.add(run.slice(at, at + 2));
    }
    return {named, words};
  }

  function askedBank(items, language) {
    const root = items.find(note => note.l === language);
    if (!root) return null;
    if (!askedBanks.has(root)) {
      const rows = items.filter(note => note.l === language).flatMap(note => (note.asked || []).flatMap(row =>
        [row[0], ...row[6].split("\n")].filter(Boolean).map(wording => ({note, row, wording, amount: AMOUNT.test(wording), ...questionWords(wording)}))));
      const seen = new Map();
      rows.forEach(entry => entry.words.forEach(word => seen.set(word, (seen.get(word) || 0) + 1)));
      // a word no listed question uses says little about which one is meant, so it counts like a common one
      const weight = word => seen.has(word) ? Math.log(1 + (rows.length + 1) / (seen.get(word) + 0.5)) : 2;
      const terms = new Set(rows.flatMap(entry => [...entry.named]));
      rows.forEach(entry => { entry.named = questionWords(entry.wording, terms).named; });      // "kv cache" and "KV cache" name the same thing
      askedBanks.set(root, {rows, weight, terms});
    }
    return askedBanks.get(root);
  }

  function directAnswer(entry, text) {
    const [question, anchor, lead, rest, ask, reply] = entry.row;
    const label = entry.note.sections.find(section => (section.anchor || "") === anchor)?.heading || entry.note.t;
    const part = {note: entry.note, anchor: anchor || "content", label, text: text || (entry.row[4] ? lead : lead + rest), passages: [text || lead]};
    const terms = [...entry.named];
    return {parts: [part], lines: [text ? {emphasis: "", text, refs: [0]} : {emphasis: lead, text: rest, refs: [0]}], terms, subject: terms,
      seen: [part.text], direct: question, next: text ? "" : ask, follow: text || !ask ? null : {ask, reply, entry}};
  }

  function askedAnswer(items, query, language, previous) {
    if (previous?.follow && fold(previous.follow.ask) === fold(query)) return directAnswer(previous.follow.entry, previous.follow.reply);
    if (previous) return null;
    const bank = askedBank(items, language);
    if (!bank?.rows.length) return null;
    const mine = questionWords(query, bank.terms);
    const amount = AMOUNT.test(query);
    if (!mine.words.size) return null;
    const several = query.split(/[?？]/).filter(part => part.trim()).length > 1;
    const total = set => [...set].reduce((sum, word) => sum + bank.weight(word), 0);
    const size = total(mine.words);
    let best = null;
    for (const entry of bank.rows) {
      if (amount && !entry.amount || [...mine.named].some(word => !entry.named.has(word))) continue;        // it names something this question doesn't
      const missing = [...entry.named].filter(word => !mine.named.has(word));
      const shared = [...mine.words].filter(word => entry.words.has(word)).reduce((sum, word) => sum + bank.weight(word), 0);
      const score = 2 * shared / (size + total(entry.words)) - 0.06 * missing.length + (entry.row[4] ? 0.03 : 0);
      if (!best || score > best.score) best = {score, entry};
    }
    // two questions in one prompt are answered part by part (search-research.js), unless they are one entry's own wording
    return best && best.score >= (several ? 0.97 : SAME_QUESTION) ? directAnswer(best.entry) : null;
  }

  // The listed question a reader is typing, with its answer, or null. Bare words ("KV cache") are a search, not a question.
  function typedAnswer(items, query, language) {
    return question.test(normalize(query)) && !practice.test(query) ? askedAnswer(items, query, language, null) : null;
  }

  function explain(items, query, language, found, previous, selected) {
    if (practice.test(query)) return null;
    if (!selected && !previous?.pinned) {
      const asked = askedAnswer(items, query, language, previous);
      // a comparison written by hand cites both notes, so it wins over a listed question that is only similar
      const written = asked && !previous && comparison.test(query) && fold(asked.direct) !== fold(query) && connect(evidence(items, language), query, null, null);
      if (asked && !(written && new Set(written.parts.map(part => part.note)).size > 1)) return asked;
    }
    const exactOnly = !previous && !planQuery(query);
    if (exactOnly && (!passages || query.length < 8 || !/[。.]$/.test(query))) return null;
    const languages = new Set([previous?.parts[0]?.note.l || previous?.origin?.note.l || language, ...items.map(note => note.l)]);
    for (const lang of languages) {
      const root = items.find(note => note.l === lang);
      if (!root) continue;
      const context = (previous?.parts[0]?.note.l || previous?.origin?.note.l) === lang ? previous : null;
      if (previous?.pinned && !context) continue;
      const curated = exactOnly ? null : connect(evidence(items, lang), query, context, selected);
      if (curated) curated.terms = fold(found.terms).split(" ");
      if (selected || !passages) return curated;
      if (!readers.has(root)) readers.set(root, passages.create(items, lang));
      const answer = readers.get(root)(query, context, curated, exactOnly);
      if (answer) return answer;
    }
    return null;
  }

  function pinnedContext(answer, part) {
    return {...answer, parts: [part], pinned: true, origin: null, subject: null,
      seen: [...new Set([...(answer.seen || []), ...(part.passages || [part.text])])].slice(-18),
      terms: [part.clause || part.label], focus: null, separate: false};
  }

  function passageText(text) {
    return text.replace(/\s+([。；，、：？！])/g, "$1").replace(/\s+\.(?=\s|$)/g, ".")
      .replace(/([。；，、：？！])\s+(?=[㐀-鿿])/g, "$1");
  }

  function sourceExcerpt(part) {
    const section = part.note.sections.find(entry => (entry.anchor || "content") === part.anchor);
    const source = section?.text || part.anchorText;
    if (typeof source !== "string" || !source.trim()) return null;
    const blocks = source.split("\n").map(block => block.trim())
      .filter(block => block && !/^(?:核对[：:]|最近审阅|前置[：:]|checked 20|last reviewed|prerequisites?:)/i.test(block));
    const passages = (part.passages || [part.text]).map(tight).filter(Boolean);
    const matches = blocks.map(block => passages.some(passage => tight(block).includes(passage)));
    const matched = matches.includes(true);
    const context = blocks.flatMap((block, index) => {
      if (!matches[index] && matched && !matches[index - 1] && !matches[index + 1]) return [];
      let text = block.replace(/^(?:一句话|in one line)\s+/i, "");
      if (!part.anchorText && !matches[index] && !/[。！？.!?）)]$/.test(text)) {
        text = text.match(/^(.+(?:[。！？]|[.!?](?=\s)))/)?.[1];
        if (!text) return [];
      }
      return [{text: passageText(text), cited: matches[index]}];
    });
    if (!matched && !part.anchorText) context.splice(2);
    return context.length ? {part, heading: section?.heading, context, matched} : null;
  }

  function exampleExcerpt(answer, part, current = sourceExcerpt(part)) {
    if (!passages) return null;
    const {note} = part;
    const prompt = note.l === "zh" ? "能举个数字例子吗？" : "Can you give a numerical example?";
    let example = passages.create([note], note.l)(prompt, pinnedContext(answer, part))?.parts[0];
    if (example?.note === note && example.anchor === "content" && part.anchor !== "content") {
      // a section's worked example never comes from the intro, so an example there must not hide one further down
      const body = {...note, sections: note.sections.filter(section => section.anchor)};
      const retry = passages.create([body], note.l)(prompt, pinnedContext(answer, {...part, note: body}))?.parts[0];
      example = retry?.note === body ? {...retry, note} : retry;
    }
    if (!example || example.note !== note || (example.anchor === "content" && part.anchor !== "content") ||
        /\d+\.\d+\.\d+|20\d\d[-年]/.test(example.text) ||
        !/\d\s*[.×=→%,/]\s*\d|[≈=×]\s*\d|\d\s*(?:[KMGT]i?B\b|倍|%|ms\b)/i.test(example.text)) return null;
    const terms = part.terms?.length ? part.terms : part.title ? [part.title] : answer.terms || [];
    const topic = fold(example.label + " " + example.text);
    if (example.anchor !== part.anchor && !terms.some(term => term.length > 1 && names(topic, fold(term)))) return null;
    if (answer.parts.some(other => other.note === note && tight(other.text).includes(tight(example.text)))) return null;
    const excerpt = sourceExcerpt(example);
    if (!excerpt?.matched) return null;
    const paragraphs = excerpt.context.filter(block => block.cited).map(block => block.text);
    if (current?.context.some(block => paragraphs.includes(block.text))) return null;
    return {...excerpt, part: {...example, passages: [example.text, ...paragraphs]}};
  }

  function modelRequest(query, language, turns, parts) {
    return {language, question: query, history: turns.slice(-3).map(turn => turn.query),
      sources: parts.map((part, index) => ({id: index + 1, title: part.note.t, section: part.label,
        text: part.passages?.length ? part.passages.join("\n") : part.text}))};
  }

  function checkedParagraphs(response, parts) {
    const paragraphs = response?.paragraphs;
    if (!Array.isArray(paragraphs) || !paragraphs.length || paragraphs.length > 5) return null;
    if (!paragraphs.every(line => typeof line?.text === "string" && line.text.trim() && line.text.length <= 700 &&
        Array.isArray(line.citations) && line.citations.length > 0 && line.citations.length <= parts.length &&
        line.citations.every(id => Number.isInteger(id) && id >= 1 && id <= parts.length))) return null;
    return paragraphs.map(line => ({text: line.text, sources: [...new Set(line.citations)].map(id => parts[id - 1])}));
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { normalize: normalize, fold: fold, safePath: safePath, prepareIndex: prepareIndex,
      rankNotes: rankNotes, excerpt: excerpt, searchNotes: searchNotes, explain: explain, sourceExcerpt, exampleExcerpt,
      modelRequest, checkedParagraphs, askedAnswer, typedAnswer };
  }
  if (typeof document === "undefined") return;
  var dialog = document.querySelector(".note-search");
  if (!dialog || typeof dialog.showModal !== "function") return;
  var language = window.SITE.lang === "en" ? "en" : "zh";
  var batchSize = 6;
  var copy = language === "zh" ? {
    original: "原题见", partial: "找到了原题，但没找到足够贴切的讲解。",
    preview: "对照", sources: "原文对照", returnAnswer: "返回回答", previousSource: "上一处", nextSource: "下一处",
    previewHint: "Shift + Enter 对照原文", switchHint: "← → 切换出处", backHint: "Esc 返回回答",
    cited: "引用段落", relatedSection: "相关小节", worked: "同篇算例", openNote: "打开完整笔记", askHere: "追问这段",
    focus: "问这段", pinned: "接着问：", unpin: "取消选段", gap: "这部分没找到依据：",
    remaining: "一次最多查四个问题。可以接着问：",
    thread: "串起来看", passages: "原文串读", parallel: "分篇对照", bridge: "接着看", follow: "接着问…", ask: "追问", back: "上一问",
    optIn: "用模型整理", consent: "将本题、最多三条历史提问和相关摘录发送给", inspect: "查看本次发送的内容", send: "仅发送这一次", cancel: "取消",
    generated: "模型整理 · 请对照原文", unavailable: "这次没能整理出带出处的回答，下方原文仍可读。",
    openSource: "新标签页打开原文", uncertain: "没找到能接上这一问的段落。可以换个说法，或回到上一问。",
    notCovered: "笔记里没找到足够的依据", rephrase: "试试换个术语，或把问题拆成两句来问。",
    start: "最近看过", hint: "试试这些：",
    compare: "放在一起看", separate: "分别查到的笔记", related: "相关笔记", first: "从这里开始", others: "其他笔记",
    note: "做本篇自测", topic: "专题自测", example: "看例子",
    within: "搜这篇", previous: "← 返回结果", section: " 个小节", specific: "在这篇笔记里找…",
    missing: "这篇里没找到", again: "换个词试试，或返回刚才的全站结果。",
    loading: "正在查找…", empty: "还没找到这条笔记", emptyHint: "试试更短的关键词，或切换到「中英一起搜」。",
    failed: "搜索暂时没加载出来", failedHint: "笔记还在，可以重试一次，或先从侧栏浏览。",
    retry: "重新加载", count: " 篇笔记", single: " 篇笔记", notes: "标题匹配", sections: "正文与小节"
  } : {
    original: "Original question:", partial: "I found the question, but not a passage that explains it.",
    preview: "Preview", sources: "Sources", returnAnswer: "Back", previousSource: "Previous source", nextSource: "Next source",
    previewHint: "Shift + Enter to preview", switchHint: "← → switch sources", backHint: "Esc back to answer",
    cited: "Cited passage", relatedSection: "Related section", worked: "Worked example", openNote: "Full note", askHere: "Ask about this",
    focus: "Ask here", pinned: "Following up on: ", unpin: "Clear selection", gap: "No evidence found for: ",
    remaining: "Only the first four questions were checked. Ask next: ",
    thread: "Across the notes", passages: "From the notes", parallel: "Separate sources", bridge: "Follow up on", follow: "Ask a follow-up…", ask: "Ask", back: "Previous",
    optIn: "Synthesize with a model", consent: "Send this question, up to three previous questions and the excerpts to", inspect: "Review what will be sent",
    send: "Send once", cancel: "Cancel", generated: "Model summary · Check against the notes", unavailable: "No cited summary available. The original passages are still below.",
    openSource: "Open source in new tab", uncertain: "No clear connection to the previous question. Try rephrasing or go back.",
    notCovered: "Not enough evidence in the notes", rephrase: "Try a different term or split the question into two parts.",
    start: "Recently read", hint: "Try:",
    compare: "Compare", separate: "Separate matches", related: "Related", first: "Start here", others: "More notes",
    note: "Quiz on this note", topic: "Topic quiz", example: "Example",
    within: "In this note", previous: "← Back to results", section: " sections", specific: "Search within this note…",
    missing: "No matching section", again: "Try another term or go back to all results.",
    loading: "Searching…", empty: "No matching notes yet", emptyHint: "Try a shorter term, or search both languages.",
    failed: "Search couldn't load", failedHint: "You can try again, or browse the notes from the sidebar.",
    retry: "Try again", count: " notes", single: " note", notes: "Matching titles", sections: "In the text"
  };
  var SUGGEST = ["Attention", "KV cache", language === "zh" ? "BM25 和向量检索有什么区别？" : "BM25 vs vector search?",
    language === "zh" ? "CLIP 和 SigLIP 的损失函数有什么区别？" : "What is the difference between CLIP and SigLIP loss?",
    language === "zh" ? "PPO 和 GRPO 有什么区别？" : "How do PPO and GRPO differ?"];
  var input = dialog.querySelector("input");
  var results = dialog.querySelector("ol");
  var more = dialog.querySelector(".note-search-more");
  var empty = dialog.querySelector(".note-search-empty");
  var status = dialog.querySelector("[role=status]");
  var scopeButtons = Array.from(dialog.querySelectorAll("[data-search-scope]"));
  var openers = Array.from(document.querySelectorAll("[data-search-open]"));
  var indexes = {}, titles = {}, ready = {}, allLanguages = false, request = 0, composing = false, opener = null, active = -1;
  var body = dialog.querySelector(".note-search-body");
  var thread = dialog.querySelector(".note-search-thread");
  var preview = null;
  const shortcuts = dialog.querySelector(".note-search-footer span");
  const defaultHint = shortcuts?.textContent;
  var turns = [];
  var modelController;
  var refine = dialog.querySelector(".note-search-refine");
  var scopes = dialog.querySelector(".note-search-scopes");
  var placeholder = input.placeholder;
  var within = null;

  async function prepareBatches(items) {
    if (!Array.isArray(items) || items.length < 32) return prepareIndex(items);
    var prepared = [];
    var start = performance.now();
    for (var offset = 0; offset < items.length; offset += 8) {
      const batch = prepareIndex(items.slice(offset, offset + 8));
      prepared.push(...batch);
      passages?.indexQuestions(batch, prepared[0]);
      if (performance.now() - start < 6) continue;
      if (window.scheduler && window.scheduler.yield) await window.scheduler.yield();
      else await new Promise(function (resume) { setTimeout(resume, 0); });
      start = performance.now();
    }
    return prepared;
  }

  // One file per language, versioned by its content: the other language loads only when asked
  // for, and a reader keeps the cached copy until the notes change.
  function fetchNotes(name, lang) {
    var version = (window.SITE.search && window.SITE.search[lang]) || window.SITE.built || "";
    return fetch((window.SITE.prefix || "") + name + "." + lang + ".json?v=" + encodeURIComponent(version))
      .then(function (response) {
        if (!response.ok) throw new Error("Search unavailable");
        return response.json();
      });
  }

  function loadIndex(lang) {
    if (!indexes[lang]) {
      indexes[lang] = fetchNotes("search-index", lang).then(prepareBatches).then(function (entries) {
          ready[lang] = true;
          return entries;
        }).catch(function (error) {
          delete indexes[lang];
          throw error;
        });
    }
    return indexes[lang];
  }

  // The same notes without the text of their sections (build.py search_titles): small enough to come first
  function loadTitles(lang) {
    titles[lang] = titles[lang] || fetchNotes("search-titles", lang).then(prepareIndex).catch(function (error) {
      delete titles[lang];
      throw error;
    });
    return titles[lang];
  }

  function loadIndexes() {
    var languages = allLanguages ? [language, language === "zh" ? "en" : "zh"] : [language];
    return Promise.all(languages.map(loadIndex)).then(function (lists) { return [].concat.apply([], lists); });
  }

  function element(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function highlighted(tag, className, text, query) {
    var node = element(tag, className);
    var words = telling(query).sort(function (left, right) { return right.length - left.length; });
    if (!words.length) { node.textContent = text; return node; }
    var pattern = new RegExp(words.map(function (word) { return word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }).join("|"), "gi");
    var offset = 0;
    for (var match of text.matchAll(pattern)) {
      // from the start of a word; a single letter (the d of √d) only where it stands alone
      if (/^[a-z0-9]/i.test(match[0]) && (/[a-z0-9]/i.test(text.charAt(match.index - 1)) ||
        (match[0].length === 1 && /[a-z0-9]/i.test(text.charAt(match.index + 1))))) continue;
      node.append(document.createTextNode(text.slice(offset, match.index)), element("mark", "", match[0]));
      offset = match.index + match[0].length;
    }
    node.append(document.createTextNode(text.slice(offset)));
    return node;
  }

  function suggestions() {
    var topics = element("span", "note-search-topics");
    SUGGEST.forEach(function (topic) {
      var button = element("button", "", topic);
      button.type = "button";
      button.addEventListener("click", function () { input.value = topic; input.focus(); render(); });
      topics.append(button);
    });
    return topics;
  }

  function emptyState(title, hint, suggest, retry) {
    results.hidden = true;
    empty.hidden = false;
    setActive(-1);
    var hintNode = element("p", "", hint);
    empty.replaceChildren(element("h3", "", title), hintNode);
    if (suggest) hintNode.append(suggestions());
    if (retry) {
      var button = element("button", "note-search-retry", copy.retry);
      button.type = "button";
      button.addEventListener("click", function () { input.focus(); render(); });
      empty.append(button);
    }
  }

  // one row of the list: an option the arrow keys reach with the cursor still in the field
  function option(link) {
    var row = element("li");
    row.setAttribute("role", "option");
    var position = results.querySelectorAll("[role=option]").length;
    row.id = "note-search-option-" + position;
    link.tabIndex = -1;
    link.addEventListener("click", function () { dialog.close(); });   // a section on this page only scrolls
    link.addEventListener("pointermove", function (event) {
      if (event.pointerType === "mouse" && position !== active) setActive(position);
    });
    row.append(link);
    results.append(row);
  }

  function options() { return Array.from(results.querySelectorAll("[role=option]")); }

  function setActive(position, reveal) {
    var rows = options();
    active = rows.length ? Math.max(-1, Math.min(position, rows.length - 1)) : -1;
    rows.forEach(function (row, index) {
      row.classList.toggle("is-active", index === active);
      row.setAttribute("aria-selected", String(index === active));
    });
    if (active >= 0) {
      input.setAttribute("aria-activedescendant", rows[active].id);
      if (reveal) rows[active].scrollIntoView({ block: "nearest" });
    } else input.removeAttribute("aria-activedescendant");
    input.setAttribute("aria-expanded", String(rows.length > 0 && !results.hidden));
  }

  function label(text) {
    var item = element("li", "note-search-group", text);
    item.setAttribute("role", "presentation");
    results.append(item);
  }

  // nothing typed: the notes this browser read last, then a few words to try
  function recent() {
    var read = Array.from(document.querySelectorAll('#side-directory [data-lib-list="recent"] a.lib-item')).slice(0, 6);
    if (!read.length) { emptyState(language === "zh" ? "搜一个词，或者直接提问" : "Start with a word or a question", copy.hint, true); return; }
    empty.hidden = true;
    results.hidden = false;
    label(copy.start);
    read.forEach(function (item) {
      var link = element("a", "note-search-result");
      link.href = item.getAttribute("href");
      var place = item.querySelector("small");
      link.append(element("strong", "note-search-title", (item.querySelector("strong") || item).textContent.trim()));
      if (place) link.append(element("span", "note-search-context", place.textContent.trim()));
      option(link);
    });
    var tail = element("li", "note-search-tail");
    tail.setAttribute("role", "presentation");
    var tip = element("p", "", copy.hint);
    tip.append(suggestions());
    tail.append(tip);
    results.append(tail);
    setActive(0);
  }

  function noteLink(item) {
    var link = element("a", "note-search-result");
    // an English result opened from a Chinese page (or the English home) says so, so a browser that
    // saved 中文 does not send it on to the Chinese edition
    var explicitLanguage = item.l === "en" && (item.u === "index.html" || language === "zh") ? "?lang=en" : "";
    link.href = (window.SITE.prefix || "") + item.u + explicitLanguage + (item.anchor ? "#" + encodeURIComponent(item.anchor) : "");
    link.lang = item.l;
    return link;
  }

  function citation(part) {
    const source = noteLink({u: part.note.u, l: part.note.l, anchor: part.anchor});
    source.className = "search-thread-source";
    source.target = "_blank";
    source.rel = "noopener";
    source.textContent = part.label + " ↗";
    source.title = part.note.t;
    source.setAttribute("aria-label", copy.openSource + ": " + part.note.t + " · " + part.label);
    return source;
  }

  function offerModel(answer, query) {
    const provider = window.SITE.noteAnswer;
    if (!provider?.name || typeof provider.generate !== "function") return;
    const area = element("div", "search-thread-model");
    area.setAttribute("aria-live", "polite");
    const start = element("button", "", copy.optIn);
    const cancel = element("button", "", copy.cancel);
    const send = element("button", "", copy.send);
    const payload = modelRequest(query, language, turns, answer.parts);
    start.onclick = function () {
      const details = element("details");
      details.append(element("summary", "", copy.inspect), element("pre", "", JSON.stringify(payload, null, 2)));
      const prompt = copy.consent + " " + provider.name + (language === "zh" ? "？" : "?");
      area.replaceChildren(element("p", "", prompt), details, send, cancel);
      cancel.focus();
    };
    cancel.onclick = function () {
      modelController?.abort();
      area.replaceChildren(start);
      start.focus();
    };
    send.onclick = async function () {
      const controller = modelController = new AbortController();
      area.replaceChildren(element("span", "", copy.loading), cancel);
      cancel.focus();
      try {
        const result = await provider.generate(payload, {signal: controller.signal});
        if (controller.signal.aborted || !area.isConnected) return;
        const paragraphs = checkedParagraphs(result, answer.parts);
        if (!paragraphs) throw new Error("Missing citations");
        area.replaceChildren(element("span", "", copy.generated));
        for (const paragraph of paragraphs) {
          const line = element("p", "", paragraph.text + " ");
          paragraph.sources.forEach(part => line.append(citation(part), " "));
          area.append(line);
        }
      } catch {
        if (!controller.signal.aborted) area.replaceChildren(element("span", "", copy.unavailable), start);
      }
    };
    area.append(start);
    thread.append(area);
  }

  function closePreview(restoreFocus) {
    if (!preview) return;
    const {panel, trigger, scrollTop, returnTo} = preview;
    preview = null;
    trigger.setAttribute("aria-expanded", "false");
    panel.remove();
    dialog.classList.remove("has-source");
    if (shortcuts) shortcuts.textContent = defaultHint + " · " + copy.previewHint;
    if (!dialog.open) return;
    place(opener);
    body.scrollTop = scrollTop;
    if (restoreFocus) returnTo.focus({preventScroll: true});
  }

  function openPreview(sources, start, answer, select) {
    closePreview();
    const panel = element("aside", "search-reader");
    panel.setAttribute("aria-label", copy.sources);
    function action(label, className, handler) {
      const button = element("button", className, label);
      button.type = "button";
      button.addEventListener("click", handler);
      return button;
    }
    const bar = element("div", "search-reader-bar");
    const back = action("← " + copy.returnAnswer, "search-reader-back", () => closePreview(true));
    const count = element("span", "search-reader-count");
    bar.append(back);
    if (sources.length > 1) {
      const prev = action("‹", "search-reader-prev", () => move(-1));
      const next = action("›", "search-reader-next", () => move(1));
      prev.setAttribute("aria-label", copy.previousSource);
      next.setAttribute("aria-label", copy.nextSource);
      bar.append(prev, count, next);
    } else bar.append(count);

    const title = element("h3", "search-reader-title");
    title.setAttribute("aria-live", "polite");
    const modes = element("div", "search-reader-modes");
    const context = action("", "search-reader-context", () => display(current));
    const worked = action(copy.worked, "search-reader-example", () => display(example));
    modes.append(context, worked);
    const article = element("div", "search-reader-body");
    article.tabIndex = 0;
    const footer = element("div", "search-reader-footer");
    panel.append(bar, title, modes, article, footer);
    let position = start, current, example;
    function display(excerpt) {
      const {part, heading} = excerpt;
      context.setAttribute("aria-pressed", String(excerpt === current));
      worked.setAttribute("aria-pressed", String(excerpt === example));
      article.lang = part.note.l;
      article.replaceChildren();
      if (heading && heading !== part.note.t) article.append(element("h4", "", heading));
      for (const block of excerpt.context) {
        article.append(element("p", block.cited ? "search-reader-match" : "", block.text));
      }
      article.scrollTop = 0;
      const link = citation(part);
      link.textContent = copy.openNote + " ↗";
      const ask = action(copy.askHere + " →", "search-reader-ask", () => select(part));
      footer.replaceChildren(link, ask);
    }
    function move(offset) {
      preview.trigger.setAttribute("aria-expanded", "false");
      position = (position + offset + sources.length) % sources.length;
      const source = sources[position];
      preview.trigger = source.button;
      source.button.setAttribute("aria-expanded", "true");
      current = source.excerpt;
      const part = current.part;
      if (!("example" in source)) source.example = exampleExcerpt(answer, part, current);
      example = source.example;
      count.textContent = copy.sources + (sources.length > 1 ? " " + (position + 1) + " / " + sources.length : "");
      title.lang = part.note.l;
      title.textContent = part.note.t;
      context.textContent = current.matched ? copy.cited : copy.relatedSection;
      context.disabled = !example;
      worked.hidden = !example;
      display(current);
    }
    panel.addEventListener("keydown", function (event) {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || sources.length < 2) return;
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      event.preventDefault();
      move(event.key === "ArrowRight" ? 1 : -1);
      if (!panel.contains(document.activeElement) || document.activeElement.hidden || document.activeElement.disabled) back.focus();
    });
    const trigger = sources[start].button;
    preview = {panel, trigger, scrollTop: body.scrollTop, returnTo: document.activeElement === input ? input : trigger};
    if (shortcuts) shortcuts.textContent = sources.length > 1 ? copy.switchHint + " · " + copy.backHint : copy.backHint;
    dialog.classList.add("has-source");
    dialog.append(panel);
    place(opener);
    move(0);
    back.focus({preventScroll: true});
  }

  function showThread(answer, query) {
    thread.hidden = false;
    var head = element("div", "search-thread-head");
    if (turns.length) {
      var back = element("button", "", "← " + copy.back);
      back.type = "button";
      back.addEventListener("click", function () {
        var last = turns.pop();
        input.value = last.query;
        input.focus({preventScroll: true});
        render(last.answer);
      });
      head.append(back, element("span", "", turns[turns.length - 1].query));
      thread.append(head);
    }
    if (answer?.parts.length && !answer.missing?.length && !answer.remaining?.length) offerModel(answer, query);
    var pin = null;
    var groups = [];
    for (const part of answer?.parts || []) {
      const last = groups.at(-1);
      if (answer.compound && last && last.note === part.note && last.anchor === part.anchor && !part.title && !part.bridge) {
        last.passages.push(part.text);
        last.clause = [last.clause, part.clause].filter(Boolean).join(" ");
      } else groups.push({...part, passages: [part.text]});
    }
    var selection = element("button", "search-thread-selection");
    selection.type = "button";
    selection.hidden = true;
    function choose(part, toggle = true) {
      closePreview();
      pin = toggle && pin === part ? null : part;
      selection.hidden = !pin;
      selection.textContent = pin ? copy.pinned + pin.label + " ×" : "";
      selection.setAttribute("aria-label", copy.unpin + (pin ? ": " + pin.label : ""));
      text.querySelectorAll(".search-thread-pin").forEach(function (button, index) {
        button.setAttribute("aria-pressed", String(groups[index] === pin));
      });
      field.focus();
    }
    selection.addEventListener("click", function () { choose(null); });
    var sources = [];
    var text = element("div", "search-thread-text");
    text.setAttribute("aria-live", "polite");
    if (!answer?.parts.length) text.append(element("p", "", answer?.origin ? copy.partial : copy.uncertain));
    else groups.forEach(function (part) {
      var line = element("p");
      line.lang = part.note.l;
      var title = part.bridge ? copy.bridge + " " + part.bridge : part.title;
      if (title && !part.text.startsWith(title)) line.append(element("strong", "", title + (part.note.l === "zh" ? "：" : ": ")));
      for (const [index, passage] of part.passages.entries()) {
        if (index) {
          text.append(line);
          line = element("p");
          line.lang = part.note.l;
        }
        line.append(passageText(passage) + " ");
      }
      const excerpt = sourceExcerpt(part);
      const actions = element("span", "search-thread-actions");
      const source = citation(part);
      const label = element("span", "search-thread-label", part.label);
      source.replaceChildren(label);
      if (part.title && part.title.length < part.label.length) {
        source.append(element("span", "search-thread-short", part.title));
      }
      source.append(" ↗");
      actions.append(source);
      if (excerpt) {
        const show = element("button", "search-thread-preview", copy.preview);
        const index = sources.length;
        show.type = "button";
        show.setAttribute("aria-expanded", "false");
        show.setAttribute("aria-label", copy.preview + ": " + part.label);
        show.title = copy.sources + (index ? "" : " (Shift + Enter)");
        show.addEventListener("click", function () {
          if (preview?.trigger === show) closePreview(true);
          else openPreview(sources, index, answer, selected => choose(selected, false));
        });
        sources.push({button: show, excerpt});
        actions.append(show);
      }
      if (groups.length > 1) {
        var button = element("button", "search-thread-pin", copy.focus);
        button.type = "button";
        button.setAttribute("aria-pressed", "false");
        button.setAttribute("aria-label", copy.focus + ": " + part.label);
        button.addEventListener("click", function () { choose(part); });
        actions.append(button);
      }
      line.append(actions);
      text.append(line);
    });
    if (answer?.missing?.length) text.append(element("p", "search-thread-gap", copy.gap + answer.missing.join(" · ")));
    if (answer?.remaining?.length) text.append(element("p", "search-thread-gap", copy.remaining + answer.remaining.join(" · ")));
    if (answer?.origin) {
      const origin = element("p", "", copy.original + " ");
      origin.append(citation(answer.origin));
      text.append(origin);
    }
    thread.append(text);
    if (sources.length && shortcuts) shortcuts.textContent = defaultHint + " · " + copy.previewHint;
    var follow = function (value, selected) {
      value = value.trim().slice(0, 256);
      if (!value) return;
      if (answer) turns.push({query: query, answer: answer, pin: selected ? null : pin});
      if (turns.length > 12) turns.shift();
      input.value = value;
      input.focus({preventScroll: true});
      render(null, selected);
    };
    var form = element("form", "search-thread-form");
    var field = element("textarea");
    field.rows = 1;
    field.maxLength = 256;
    field.placeholder = copy.follow;
    field.setAttribute("aria-label", copy.follow);
    field.setAttribute("enterkeyhint", "send");
    field.autocomplete = "off";
    field.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && !event.isComposing && !event.shiftKey) {
        event.preventDefault();
        event.stopPropagation();
        follow(field.value);
      }
    });
    var submit = element("button", "", copy.ask);
    submit.type = "submit";
    form.addEventListener("submit", function (event) { event.preventDefault(); follow(field.value); });
    form.append(field, submit);
    thread.append(selection, form);
    if (answer?.suggestion) {
      var suggest = element("button", "search-thread-next", answer.suggestion.prompt + " →");
      suggest.type = "button";
      suggest.addEventListener("click", function () { follow(answer.suggestion.prompt, answer.suggestion.id); });
      thread.append(suggest);
    }
  }

  function appendStep(step) {
    var link = noteLink(step);
    link.classList.add("note-search-step");
    var title = step.t;
    if (step.quiz === "note") title = copy.note;
    if (step.quiz === "topic") title = copy.topic + " · " + step.t;
    if (step.example) title = copy.example + " · " + step.t;
    link.append(element("span", "", title));
    option(link);
  }

  function clearScope() {
    if (!within) return;
    input.value = within.query;
    input.placeholder = placeholder;
    scopes.hidden = false;
    within = null;
  }

  function scopeAction(note) {
    if (!refine) return;
    refine.hidden = !within && !note;
    refine.textContent = within ? copy.previous : copy.within;
    refine.onclick = function () {
      if (within) clearScope();
      else if (note) {
        within = {note: note, query: input.value};
        scopes.hidden = true;
        input.placeholder = copy.specific;
        input.value = "";
      }
      input.focus();
      render();
    };
  }

  async function render(restored, selected) {
    closePreview();
    if (shortcuts) shortcuts.textContent = defaultHint;
    modelController?.abort();
    var current = ++request;
    var query = input.value.trim().slice(0, 256);
    more.hidden = true;
    more.onclick = null;
    status.textContent = "";
    if (thread) {
      thread.hidden = true;
      thread.replaceChildren();
    }
    results.replaceChildren();
    body.scrollTop = 0;
    results.hidden = true;
    empty.hidden = true;
    setActive(-1);
    scopeAction(null);
    if (!query && !within) { recent(); return; }
    if (composing) return;
    if (!ready[language] || (allLanguages && !(ready.zh && ready.en))) {
      emptyState(copy.loading, "");
    }
    try {
      var index = await loadIndexes();
      if (current !== request || !dialog.open) return;
      var found = within ? searchSections(within.note, query) : searchNotes(index, query, language, allLanguages);
      var answer = null;
      if (thread && !within) {
        const prior = turns[turns.length - 1];
        const context = prior?.pin ? pinnedContext(prior.answer, prior.pin) : prior?.answer;
        answer = restored || explain(index, query, language, found, context, selected);
        if (answer || turns.length) showThread(answer, query);
        if (answer?.parts.length && (answer.origin || turns.length || found.partial || answer.parts[0].note.u !== found.hits[0]?.u)) {
          var sources = Array.from(new Set(answer.parts.map(function (part) { return part.note; })));
          var supporting = sources.map(function (note) {
            var part = answer.parts.find(function (piece) { return piece.note === note; });
            return {u: note.u, t: note.t, l: note.l, s: note.s, d: note.d, deep: note.x,
              anchor: part.anchor, preview: "", heading: "", titleMatch: true};
          });
          var other = turns.length ? [] : found.hits.filter(function (hit) {
            return !sources.some(function (note) { return note.u === hit.u; });
          });
          found.hits = supporting.concat(other);
          found.steps = [];
          found.guide = "";
          found.selectQuiz = false;
        }
        if (!found.hits.length && turns.length) { status.textContent = copy.related; return; }
      }
      var hits = found.hits;
      var terms = found.terms;
      var guide = found.guide;
      var unit = within ? (language === "en" && hits.length === 1 ? " section" : copy.section) : hits.length === 1 ? copy.single : copy.count;
      var total = hits.length + unit;
      status.textContent = total;
      if (!hits.length) {
        if (!within && !answer && question.test(query)) {
          emptyState(copy.notCovered, copy.rephrase);
          return;
        }
        emptyState(within ? copy.missing : copy.empty, within ? copy.again : copy.emptyHint);
        return;
      }
      if (within) label(within.note.t);
      else if (guide && guide !== "separate" && !found.partial) {
        scopeAction(index.find(function (entry) {
          return entry.u === hits[0].u && entry.sections.some(function (section) { return section.anchor && section.heading; });
        }));
      }
      empty.hidden = true;
      results.hidden = false;
      // notes named for the query first, then the sections that mention it (round 10)
      var named = hits.filter(function (item) { return item.titleMatch; });
      var inSections = hits.filter(function (item) { return !item.titleMatch; });
      var ordered = guide ? hits : named.concat(inSections);
      var shown = 0;
      function appendResult(item, position) {
        if (guide && position === 1 && guide !== "separate") {
          label(copy.others);
        } else if (!within && !guide && named.length && inSections.length && (position === 0 || position === named.length)) {
          label(position === 0 ? copy.notes : copy.sections);
        }
        var lead = guide && (position === 0 || guide === "separate");
        var link = noteLink(item);
        if (lead) link.classList.add("note-search-lead");
        // the title (and the section a hit opens at); on the right, where the note sits ("topic · group"),
        // with a language tag only on a note in the other language; under it, one line of the text
        link.append(highlighted("strong", "note-search-title", item.t, terms));
        var context = element("span", "note-search-context");
        if (item.deep) context.append(element("span", "note-search-depth", language === "zh" ? "深读" : "Deep dive"));
        var place = item.deep ? item.s.replace(/ · (?:深入|deep dive)$/i, "") : item.s;
        if (!lead && !within) context.append(highlighted("span", "note-search-category", place, terms));
        if (item.l !== language) context.append(element("span", "note-search-language", item.l === "en" ? "EN" : "ZH"));
        if (context.children.length) link.append(context);
        if (item.heading) link.append(highlighted("span", "note-search-section", item.heading, terms));
        // a note found as a whole shows its own one line (site/summaries.toml); a section shows its text
        var prose = item.preview.replace(/^(?:一句话|in one line)\s*/i, "");
        var summary = !item.heading && item.d ? item.d : excerpt(prose, terms);
        if (lead && item.heading) {
          summary = prose.slice(0, 200) + (prose.length > 200 ? "…" : "");
        }
        if (summary) link.append(highlighted("span", "note-search-excerpt", summary, terms));
        option(link);
        if (!position) found.steps.forEach(appendStep);
      }
      function showBatch() {
        if (current !== request || !dialog.open) return;
        var start = shown;
        var firstNew = options().length;
        shown = Math.min(start + batchSize, ordered.length);
        for (var position = start; position < shown; position++) appendResult(ordered[position], position);
        var remaining = ordered.length - shown;
        more.hidden = !remaining;
        more.textContent = language === "zh" ? "再看 " + Math.min(batchSize, remaining) + (within ? " 个小节" : " 篇") : "Show " + Math.min(batchSize, remaining) + " more";
        status.textContent = total + (remaining && !within ? (language === "zh" ? " · 已显示 " + shown + " 篇" : " · Showing " + shown) : "");
        if (answer) status.textContent = answer.separate ? copy.parallel : answer.excerpts ? copy.passages : answer.contrast ? copy.compare : copy.thread;
        else if (guide) status.textContent = found.partial ? copy.related : guide === "start" ? copy.first : copy[guide];
        if (start) { input.focus({preventScroll: true}); setActive(firstNew, true); }
      }
      more.onclick = showBatch;
      showBatch();
      setActive(found.selectQuiz ? 1 : 0);
    } catch (error) {
      if (current !== request || !dialog.open) return;
      status.textContent = copy.failed;
      emptyState(copy.failed, copy.failedHint, false, true);
    }
  }

  function openSearch(trigger) {
    if (dialog.open) { closePreview(); input.focus(); return; }
    opener = trigger;
    document.dispatchEvent(new Event("notes:search-opening"));
    var menu = document.querySelector(".icon-btn.menu");
    if (menu && menu.getAttribute("aria-expanded") === "true") { menu.click(); opener = menu; }
    dialog.showModal();
    fitSearch();
    document.documentElement.classList.add("search-is-open");
    input.focus();
    input.select();
    warm();
    render();
  }

  // on a wide screen the dialog opens over the field in the top bar, centred on it; elsewhere near the top
  function place(trigger) {
    if (!dialog.style) return;
    dialog.style.removeProperty("left");
    dialog.style.removeProperty("margin-left");
    var field = trigger && trigger.closest && trigger.closest(".topbar .search-toggle");
    if (preview || !field || window.innerWidth < 900) return;
    var box = field.getBoundingClientRect();
    var width = Math.min(680, window.innerWidth - 32);
    var left = Math.max(16, Math.min(box.left + box.width / 2 - width / 2, window.innerWidth - width - 16));
    dialog.style.marginLeft = "0";
    dialog.style.left = left + "px";
  }

  function fitSearch() {
    if (!dialog.open || !dialog.style) return;
    place(opener);
    if (window.visualViewport) dialog.style.setProperty("--search-height", window.visualViewport.height + "px");
  }

  // start fetching the moment a reader reaches for search, not when the dialog opens
  function warm() { loadIndex(language).catch(function () {}); }
  var platform = typeof navigator === "undefined" ? "" : navigator.platform || navigator.userAgent || "";
  var apple = /Mac|iPhone|iPad/.test(platform);
  if (window.StudyDesk && window.StudyWeave && window.StudyArt && window.StudyResearch && window.StudyTools) {
    window.StudyDesk({dialog, openers, language, copy, apple, loadIndex, loadTitles, hasIndex: lang => Boolean(ready[lang]),
      searchNotes, searchSections, typedAnswer,
      explain, pinnedContext, sourceExcerpt, exampleExcerpt, passageText, noteLink, excerpt, highlighted, modelRequest, checkedParagraphs});
    return;
  }
  if (window.visualViewport) window.visualViewport.addEventListener("resize", fitSearch);
  if (window.addEventListener) window.addEventListener("resize", fitSearch);
  openers.forEach(function (button) {
    button.hidden = false;
    var key = button.querySelector && button.querySelector("kbd");   // the cover's box names the shortcut
    if (key && !apple) key.textContent = "Ctrl K";
    button.addEventListener("click", function () { openSearch(button); });
    ["pointerenter", "pointerdown", "focus"].forEach(function (name) { button.addEventListener(name, warm); });
  });
  dialog.querySelector(".note-search-close").addEventListener("click", function () { dialog.close(); });
  dialog.addEventListener("cancel", function (event) {
    if (!preview) return;
    event.preventDefault();
    closePreview(true);
  });
  dialog.addEventListener("close", function () {
    closePreview();
    request++;
    modelController?.abort();
    if (thread) thread.replaceChildren();
    Object.values(indexes).forEach(index => index.then(items => readers.delete(items[0]), () => {}));
    clearScope();
    if (turns.length) input.value = turns[0].query;
    turns = [];
    composing = false;
    document.documentElement.classList.remove("search-is-open");
    if (opener && opener.isConnected) opener.focus({ preventScroll: true });
  });
  dialog.addEventListener("click", function (event) {
    if (event.target !== dialog) return;
    var bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
  input.addEventListener("compositionstart", function () {
    closePreview();
    if (shortcuts) shortcuts.textContent = defaultHint;
    modelController?.abort();
    composing = true;
    turns = [];
    if (thread) thread.hidden = true;
    request++;
    results.replaceChildren();
    results.hidden = true;
    more.hidden = true;
    status.textContent = "";
    scopeAction(null);
    setActive(-1);
  });
  input.addEventListener("compositionend", function () { composing = false; render(); });
  input.addEventListener("input", function () {
    if (!within) turns = [];
    if (!composing) render();
  });
  scopeButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      allLanguages = button.dataset.searchScope === "all";
      scopeButtons.forEach(function (item) { item.setAttribute("aria-pressed", String(item === button)); });
      render();
    });
  });
  dialog.addEventListener("keydown", function (event) {
    if (event.defaultPrevented) return;
    if (event.key === "Tab") {
      var controls = Array.from(dialog.querySelectorAll("button:not([disabled]), input:not([disabled]), textarea:not([disabled]), a[href]"))
        .filter(function (control) {
          return !control.closest("[hidden]") && control.tabIndex !== -1 && (!preview || control.getClientRects().length);
        });
      var boundary = event.shiftKey ? controls[0] : controls[controls.length - 1];
      if (controls.length && document.activeElement === boundary) {
        event.preventDefault();
        controls[event.shiftKey ? controls.length - 1 : 0].focus();
      }
      return;
    }
    if (event.isComposing || composing) return;
    if (event.key === "Escape") {
      event.preventDefault();
      if (preview) closePreview(true);
      else dialog.close();
      return;
    }
    if (event.key === "Enter" && event.shiftKey && document.activeElement === input && thread && !thread.hidden) {
      const trigger = thread.querySelector(".search-thread-preview");
      if (trigger) {
        event.preventDefault();
        trigger.click();
        return;
      }
    }
    var rows = options();
    if (!rows.length || document.activeElement !== input || results.hidden) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      setActive((active + (event.key === "ArrowDown" ? 1 : rows.length - 1)) % rows.length, true);
    } else if (event.key === "Enter" && active >= 0) {
      event.preventDefault();
      var link = rows[active].querySelector("a");
      if (event.metaKey || event.ctrlKey) window.open(link.href, "_blank", "noopener");
      else link.click();
    }
  });
  document.addEventListener("keydown", function (event) {
    var target = event.target;
    if (event.isComposing || composing || event.altKey || event.defaultPrevented) return;
    var command = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k";
    var slash = event.key === "/" && !event.metaKey && !event.ctrlKey && !event.shiftKey &&
      !target.closest("input, textarea, select, [contenteditable]:not([contenteditable=false])");
    if ((command || slash) && !document.querySelector("dialog[open]:not(.note-search)")) {
      event.preventDefault();
      openSearch(target);
    }
  });
}());
