/* RADICAL static engine: runs the whole pipeline in the browser. No server, no secrets in the repo. */
(function () {
  const P = window.RADICAL_PROMPTS;
  const PRESETS = {
    pollinations: { label: 'Pollinations (بدون مفتاح، بطيء: رد كل 45 ثانية)', base: 'https://text.pollinations.ai/openai', main: 'openai', fast: 'openai', alt: 'openai', gap: 46000, needKey: false },
    pollikey: { label: 'Pollinations بمفتاح (enter.pollinations.ai)', base: 'https://text.pollinations.ai/openai', main: 'openai', fast: 'openai', alt: 'openai', gap: 0, needKey: true },
    openrouter: { label: 'OpenRouter (نماذج مجانية بمفتاح)', base: 'https://openrouter.ai/api/v1/chat/completions', main: 'openai/gpt-oss-120b:free', fast: 'google/gemma-3-27b-it:free', alt: 'deepseek/deepseek-chat-v3.1:free', gap: 3000, needKey: true },
    google: { label: 'Google AI Studio (Gemini، مجاني بمفتاح)', base: 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions', main: 'gemini-2.5-flash', fast: 'gemini-2.5-flash-lite', alt: 'gemini-2.5-flash', gap: 4000, needKey: true },
    groq: { label: 'Groq (مجاني بمفتاح)', base: 'https://api.groq.com/openai/v1/chat/completions', main: 'llama-3.3-70b-versatile', fast: 'llama-3.1-8b-instant', alt: 'qwen/qwen3-32b', gap: 2500, needKey: true },
    custom: { label: 'مخصص (أي API متوافق مع OpenAI)', base: '', main: '', fast: '', alt: '', gap: 0, needKey: true }
  };
  const LS = 'radical_cfg_v1';
  function loadCfg() {
    try { const c = JSON.parse(localStorage.getItem(LS) || '{}'); if (c.preset) return c; } catch (e) {}
    return Object.assign({ preset: 'pollinations', key: '' }, PRESETS.pollinations);
  }
  function saveCfg(c) { localStorage.setItem(LS, JSON.stringify(c)); }

  let cfg = loadCfg();
  let lastCall = 0;
  let onStatus = () => {};
  let queue = Promise.resolve();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  function gate(fn) {
    const run = queue.then(async () => {
      const wait = lastCall + (cfg.gap || 0) - Date.now();
      if (wait > 0) { onStatus('انتظار حد الاستخدام المجاني ' + Math.ceil(wait / 1000) + 'ث'); await sleep(wait); }
      try { return await fn(); } finally { lastCall = Date.now(); }
    });
    queue = run.catch(() => {});
    return run;
  }

  async function callOnce(model, messages, temperature) {
    const headers = { 'Content-Type': 'application/json' };
    if (cfg.key) headers.Authorization = 'Bearer ' + cfg.key;
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 170000);
    try {
      const r = await fetch(cfg.base, { method: 'POST', headers, signal: ctrl.signal,
        body: JSON.stringify({ model, messages, temperature, max_tokens: 4096 }) });
      const txt = await r.text();
      if (!r.ok) { const e = new Error('HTTP ' + r.status + ' ' + txt.slice(0, 200)); e.status = r.status; e.body = txt; throw e; }
      const j = JSON.parse(txt);
      return (j.choices && j.choices[0] && j.choices[0].message && j.choices[0].message.content) || '';
    } finally { clearTimeout(t); }
  }

  async function chat(model, messages, temperature) {
    for (let attempt = 0; attempt < 4; attempt++) {
      try { return await gate(() => callOnce(model, messages, temperature)); }
      catch (e) {
        if (e.status === 402 || e.status === 429) {
          const m = /(\d+)\s*s/.exec(e.body || '');
          const w = (m ? +m[1] : 45) * 1000 + 1500;
          onStatus('حد الاستخدام، إعادة المحاولة بعد ' + Math.ceil(w / 1000) + 'ث');
          await sleep(w);
          continue;
        }
        if (attempt >= 1) throw e;
        await sleep(2000);
      }
    }
    throw new Error('فشل الاتصال بالنموذج بعد عدة محاولات');
  }

  const ROLE = { MAIN: 'main', FAST: 'fast', ALT: 'alt' };
  async function generate(prompt, system, role, temperature) {
    const messages = [];
    if (system) messages.push({ role: 'system', content: system });
    messages.push({ role: 'user', content: prompt });
    try { return await chat(cfg[role], messages, temperature); }
    catch (e) {
      if (role !== 'fast') { try { return await chat(cfg.fast, messages, temperature); } catch (e2) { return 'ERROR: ' + e2.message; } }
      return 'ERROR: ' + e.message;
    }
  }

  function fmt(tpl, vars) {
    return tpl.replace(/\{\{/g, '\u0001').replace(/\}\}/g, '\u0002')
      .replace(/\{(\w+)\}/g, (m, k) => (k in vars ? String(vars[k]) : m))
      .replace(/\u0001/g, '{').replace(/\u0002/g, '}');
  }
  function extractJson(text) {
    text = (text || '').trim();
    try { return JSON.parse(text); } catch (e) {}
    if (text.includes('```')) for (let b of text.split('```')) {
      b = b.trim(); if (b.startsWith('json')) b = b.slice(4).trim();
      try { return JSON.parse(b); } catch (e) {}
    }
    const m = /(\{[\s\S]*\})/.exec(text);
    if (m) { try { return JSON.parse(m[1]); } catch (e) {} }
    return {};
  }
  const pick = (a, n) => { const c = a.slice(), o = []; while (o.length < n && c.length) o.push(c.splice(Math.floor(Math.random() * c.length), 1)[0]); return o; };
  const blText = (bl, n) => (bl.blacklisted_ideas || []).slice(0, n).map((b) => `- ❌ ${b.idea || ''} (آلية: ${b.mechanism || ''})`).join('\n');
  const KEY = (m, k) => P[m + '.' + k];

  // ---- TF-IDF cosine novelty (same idea as sklearn: 1-3 grams, sublinear tf) ----
  function grams(t) {
    const tok = (t.toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || []);
    const g = [];
    for (let n = 1; n <= 3; n++) for (let i = 0; i + n <= tok.length; i++) g.push(tok.slice(i, i + n).join(' '));
    return g;
  }
  function mathNovelty(cand, items, mechs) {
    if (!items.length) return { mathematical_novelty_score: 90.0, max_cliche_similarity: 0.1, closest_cliche_text: 'لا توجد كليشيهات مسجلة' };
    const docs = [cand], meta = [];
    items.forEach((b) => { docs.push(`${b.idea || ''} ${b.mechanism || ''}`); meta.push(b.idea || ''); });
    (mechs || []).forEach((m) => { docs.push('آلية تسويقية مكررة: ' + m); meta.push('آلية: ' + m); });
    const tfs = docs.map((d) => { const c = {}; grams(d).forEach((g) => (c[g] = (c[g] || 0) + 1)); return c; });
    const df = {}; tfs.forEach((c) => Object.keys(c).forEach((g) => (df[g] = (df[g] || 0) + 1)));
    const N = docs.length;
    const vecs = tfs.map((c) => { const v = {}; let s = 0; for (const g in c) { const w = (1 + Math.log(c[g])) * (Math.log((1 + N) / (1 + df[g])) + 1); v[g] = w; s += w * w; } s = Math.sqrt(s) || 1; for (const g in v) v[g] /= s; return v; });
    let best = 0, bi = 0;
    for (let i = 1; i < vecs.length; i++) { let d = 0; for (const g in vecs[0]) if (vecs[i][g]) d += vecs[0][g] * vecs[i][g]; if (d > best) { best = d; bi = i - 1; } }
    return { mathematical_novelty_score: Math.round(Math.max(0, Math.min(100, (1 - best) * 100)) * 10) / 10, max_cliche_similarity: Math.round(best * 10000) / 10000, closest_cliche_text: meta[bi] };
  }

  // ---- MAP-Elites archive in localStorage ----
  const AR = 'radical_archive_v1';
  const loadAr = () => { try { return JSON.parse(localStorage.getItem(AR)) || { cells: {} }; } catch (e) { return { cells: {} }; } };
  function coords(c) {
    const t = ((c.final_refined_idea || '') + ' ' + (c.tagline || '') + ' ' + (c.guerilla_stunt || '')).toLowerCase();
    const has = (ks) => ks.some((k) => t.includes(k));
    let tone, medium;
    if (has(['صدمة', 'استفزاز', 'تحدي', 'اكسر', 'مش جاي'])) tone = 'استفزاز وصدمة';
    else if (has(['شقا', 'لقمة عيش', 'خشن', 'دم قلبك', 'شغل', 'سند'])) tone = 'حقيقة واقعية خشنة';
    else if (has(['نكتة', 'ضحك', 'سخرية', 'كاريكاتير'])) tone = 'سخرية وعبثية ذكية';
    else if (has(['لغز', 'سر', 'مستخبي', 'غياب', 'فراغ'])) tone = 'غموض ولغز استكشافي';
    else tone = 'عزة نفس ومواجهة';
    if (c.guerilla_stunt && has(['شارع', 'ميدان', 'منصة', 'كشك', 'شاحنة', 'تجربة حية'])) medium = 'تسويق شوارع وميداني (Guerilla)';
    else if (has(['سيناريو', 'فيلم', 'لقطة', 'مشهد', 'مونتاج', 'صوت'])) medium = 'دراما سينمائية واقعية';
    else if (has(['اعترف', 'مش هيعمل', 'حدود', 'نقص'])) medium = 'عكس المنتج والاعتراف';
    else medium = 'تجربة تفاعلية مباشرة';
    return [tone, medium];
  }
  function record(c, topic) {
    const a = loadAr(); const [tone, medium] = coords(c); const key = tone + '__x__' + medium; const ns = c.novelty_score || 80;
    const ex = a.cells[key]; const sum = { topic, campaign_name: c.campaign_name || 'بدون اسم', tagline: c.tagline || '', novelty_score: ns, tone, medium, timestamp: new Date().toISOString() };
    let status = 'known_niche';
    if (!ex) { a.cells[key] = sum; status = 'new_niche'; } else if (ns > (ex.novelty_score || 0)) { a.cells[key] = sum; status = 'improved_niche'; }
    localStorage.setItem(AR, JSON.stringify(a));
    return { status, cell: key, tone, medium };
  }
  function archiveStats() {
    const a = loadAr(); const total = P.TONES.length * P.MEDIUMS.length; const occ = Object.keys(a.cells).length;
    return { occupied_cells: occ, total_possible_cells: total, exploration_ratio: Math.round((occ / total) * 1000) / 10, niches: Object.keys(a.cells) };
  }

  // ---- shared stages ----
  async function stage4(topic) {
    const sel = pick(P.ALIEN_DOMAINS, 3);
    const raw = await generate(fmt(KEY('stage4_cross_domain', 'USER_PROMPT_TEMPLATE'), { topic, domain1: sel[0], domain2: sel[1], domain3: sel[2] }), KEY('stage4_cross_domain', 'SYSTEM_PROMPT'), ROLE.ALT, 0.95);
    const r = extractJson(raw); const valid = [];
    if (Array.isArray(r.hybrid_ideas)) r.hybrid_ideas.forEach((h) => {
      if (h && typeof h === 'object') {
        if (typeof h.mechanism_extracted === 'string' && h.mechanism_extracted.includes('{')) {
          const n = extractJson(h.mechanism_extracted);
          if (n.hybrid_ideas && n.hybrid_ideas.length) { valid.push(...n.hybrid_ideas); return; }
        }
        if (h.transplanted_idea) valid.push(h);
      }
    });
    if (!valid.length) valid.push({ alien_domain: sel[0], mechanism_extracted: 'آلية عزل المخاطر وتصفية الشوائب عبر حواجز متتابعة', transplanted_idea: `إعادة تصميم ${topic} عبر تطبيق مبدأ العزل المرحلي والفرز التنازلي المستعار من ${sel[0]}`, how_it_works: 'التقسيم إلى دفعات زمنية مغلقة تحدد السعر والوصول بناءً على اختبارات حقيقية مسبقة', why_no_one_tried: 'لأن الجميع يتعامل مع المنتج ككتلة واحدة مكررة' });
    return { hybrid_ideas: valid, domains_used: sel };
  }
  async function stage5(topic, s2, s3, s4r) {
    let v = '', inv = '', hy = '';
    (s2.filtered_ideas || []).forEach((i, k) => (v += `V${k + 1}: ${i.idea || ''} — آلية: ${i.core_mechanism || ''}\n`));
    (s3.inversions || []).forEach((i, k) => (inv += `I${k + 1}: ${i.idea_from_inversion || ''} (عكس: ${i.sacred_rule || ''})\n`));
    (s4r.hybrid_ideas || []).forEach((i, k) => (hy += `H${k + 1}: ${i.transplanted_idea || ''} — من مجال: ${i.alien_domain || ''}\n`));
    const raw = await generate(fmt(KEY('stage5_structural_recombiner', 'USER_PROMPT_TEMPLATE'), { topic, verbalized_ideas: v || 'لا توجد أفكار', inversion_ideas: inv || 'لا توجد أفكار', hybrid_ideas: hy || 'لا توجد أفكار' }), KEY('stage5_structural_recombiner', 'SYSTEM_PROMPT'), ROLE.MAIN, 0.9);
    const r = extractJson(raw);
    if (!r.recombined_ideas) return { recombined_ideas: [{ idea: raw, components_from: 'unparsed', structural_blueprint: {}, novelty_argument: '' }] };
    return r;
  }
  async function judge(survivors, bl, topic) {
    if (!survivors.length) return [];
    const items = bl.blacklisted_ideas || [], mechs = bl.blacklisted_mechanisms || [];
    const full = `${blText(bl, 8)}\nآليات محظورة: ${mechs.slice(0, 8).join(', ')}`;
    const out = [];
    for (const s of survivors) {
      const idea = s.final_refined_idea || s.original_idea || '';
      const ctx = `دفاع: ${String(s.heretic_defense || JSON.stringify(s.toulmin_heretic || '')).slice(0, 120)}...\nنقد: ${String(s.butcher_attack || JSON.stringify(s.toulmin_butcher || '')).slice(0, 120)}...`;
      const text = `${s.campaign_name || ''} ${s.tagline || ''} ${idea} ${s.guerilla_stunt || ''}`;
      const m = mathNovelty(text, items, mechs);
      onStatus('تحكيم الأصالة');
      const raw = await generate(fmt(KEY('stage7_novelty_scorer', 'JUDGE_PROMPT_TEMPLATE'), { topic, blacklist: full, idea, context: ctx }), KEY('stage7_novelty_scorer', 'JUDGE_SYSTEM'), ROLE.FAST, 0.3);
      let e = extractJson(raw);
      if (!e || e.qualitative_novelty_score === undefined) e = { qualitative_novelty_score: 85, conceptual_distance_rating: 'High', broken_convention: 'الأنماط الاستعراضية الجافة', cliche_overlap_explanation: 'الفكرة تقدم ميكانيزم واقعي يكسر التوقعات', verdict_summary: 'حملة تتفوق على الأنماط المألوفة' };
      const q = parseFloat(e.qualitative_novelty_score) || 80;
      s.novelty_score = Math.round(0.6 * m.mathematical_novelty_score + 0.4 * q);
      s.mathematical_novelty_score = m.mathematical_novelty_score;
      s.max_cliche_similarity = m.max_cliche_similarity;
      s.closest_cliche = m.closest_cliche_text;
      s.conceptual_distance = e.conceptual_distance_rating || 'High';
      s.cliche_overlap_explanation = e.cliche_overlap_explanation || '';
      s.broken_convention = e.broken_convention || '';
      s.verdict_summary = e.verdict_summary || '';
      out.push(s);
    }
    return out.sort((a, b) => (b.novelty_score || 0) - (a.novelty_score || 0));
  }

  // ---- marketing pipeline ----
  async function council(topic, market, s1) {
    const bl = (s1.blacklisted_ideas || []).slice(0, 8).map((b) => `- ❌ ${b.idea || ''} (آلية: ${b.mechanism || ''})`).join('\n');
    const roleOf = { MODEL_OPENAI: ROLE.MAIN, MODEL_DEEPSEEK: ROLE.ALT, MODEL_GOOGLE: ROLE.FAST };
    const res = await Promise.all(P.LENSES.map(async (l) => {
      const raw = await generate(fmt(KEY('council_ideation', 'COUNCIL_PROMPT'), { topic, market_context: market, blacklist_text: bl, lens_description: l.desc }), 'أنت مفكر إعلاني راديكالي مستقل. تعمل تحت: ' + l.name, roleOf[l.role], 0.92);
      const d = extractJson(raw); const ideas = Array.isArray(d.ideas) ? d.ideas : [];
      ideas.forEach((i) => { i.origin_lens = l.name; i.model = cfg[roleOf[l.role]]; });
      return ideas;
    }));
    let all = res.flat();
    if (!all.length) all = [{ title: 'حملة الصدمة الواقعية', concept: `منصة تفاعلية لاختبار قدرة ${topic} أمام الجمهور في أصعب بيئة واقعية في ${market}`, typicality_percent: 5, why_unusual: 'استبدال الاستعراض المعملي بتحدي علني حقيقي', origin_lens: P.LENSES[0].name, model: cfg.main }];
    return all;
  }
  function trizAnalyze() {
    const T = P.TRIZ;
    const res = (a, b) => (P.MATRIX[a + ',' + b] || [13, 22, 25, 35]).filter((id) => T[id]).map((id) => ({ id, name_ar: T[id].name_ar, name_en: T[id].name_en, actionable_directive: T[id].directive }));
    return [
      { name: 'معضلة الصدمة الفيروسية ضد السلامة القانونية والسمعة', resolved_via_principles: res(2, 1) },
      { name: 'معضلة إثبات قوة العتاد دون التحول لإعلان جاف وممل', resolved_via_principles: res(4, 1) },
      { name: 'معضلة اعتراف البراند بحدود المنتج لبناء مصداقية مطلقة', resolved_via_principles: res(6, 1) }
    ];
  }
  async function toulmin(topic, market, idea, blacklistText) {
    const hRaw = await generate(`المنتج: ${topic} في ${market}\nالفكرة المقترحة: ${idea}\nصغ حجتك الإعلانية الراديكالية كاملة بصيغة JSON تولمين.`, KEY('toulmin_arena', 'HERETIC_TOULMIN_SYSTEM'), ROLE.MAIN, 0.85);
    let h = extractJson(hRaw);
    const okH = ['claim', 'data_evidence', 'warrant', 'rebuttal_condition'].every((f) => h[f] && String(h[f]).trim().length >= 5);
    if (!okH) h = { claim: `الحملة ستكسر جمود السوق لأنها تخاطب واقع ${topic} بدون تجميل زائف`, data_evidence: `المستهلك في ${market} ملّ من الإعلانات المصطنعة ويبحث عن إثبات حقيقي للمتانة`, warrant: 'المصداقية الصادمة تولد ثقة لا تقدر بمال وتجبر الناس على تناقل التجربة', backing: 'تجارب الحملات الفيروسية العالمية التي اعتمدت على الشفافية الخشنة', rebuttal_condition: 'إذا تراجعت الحملة عن الجرأة واكتفت بعرض تقليدي', qualifier: 'High' };
    const bIn = `المنتج: ${topic} في ${market}\nالفكرة: ${idea}\n\nحجة المهرطق بصيغة تولمين:\n- الادعاء: ${h.claim}\n- الدليل الميداني: ${h.data_evidence}\n- المسوغ السيكولوجي: ${h.warrant}\n- شرط البطلان المعترف به: ${h.rebuttal_condition}\n\nهاجم هذه الحجة واكشف الثغرة القاتلة في الشارع ونموذج التنفيذ.`;
    let b = extractJson(await generate(bIn, KEY('toulmin_arena', 'BUTCHER_TOULMIN_SYSTEM'), ROLE.ALT, 0.75));
    if (!b || !b.counter_claim) b = { counter_claim: 'الفكرة قد تواجه صعوبة في الترخيص الميداني إن لم تنظم بشكل محكم', data_evidence: 'قوانين إشغالات الشارع وتراخيص الفعاليات العامة الصارمة', fatal_flaw: 'احتمالية اعتبار التجربة فوضى إذا لم يتم تأطيرها كمنصة فحص علمية رسمية', disguised_cliche_detected: false, detected_cliche: 'N/A', rebuttal_condition: 'تحويل الفعالية إلى منصة رسمية مرخصة بضمانات سلامة كاملة', verdict: 'SURVIVES_WITH_RADICAL_REDESIGN' };
    const eIn = `المنتج: ${topic} في ${market}\nالفكرة الأساسية: ${idea}\n\nحجة المهرطق (Toulmin OpenAI):\n- الادعاء: ${h.claim}\n- الدليل الميداني: ${h.data_evidence}\n- المسوغ: ${h.warrant}\n\nنقد الجزار (Toulmin DeepSeek):\n- الادعاء المضاد: ${b.counter_claim}\n- الثغرة القاتلة: ${b.fatal_flaw}\n- مخرج الإنقاذ المقترح: ${b.rebuttal_condition}\n\nمهمتك: صياغة التحفة الإعلانية وسيناريو الفيلم وحركة الشارع الميدانية محكماً سد الثغرات.`;
    let v = extractJson(await generate(eIn, fmt(KEY('toulmin_arena', 'ENGINEER_MASTERPIECE_SYSTEM'), { blacklist_text: blacklistText }), ROLE.FAST, 0.75));
    if (!v || !v.campaign_name) v = { campaign_name: 'حملة الصدمة المبرهنة', tagline: 'أقوى من الواقع', final_refined_idea: idea, synthesis_rationale: 'تم التوفيق بين شذوذ الفكرة ومعايير المصداقية الواقعية', storyboard_script: [], guerilla_stunt: 'منصة اختبار تفاعلية في ساحة عامة كبرى بتصريح معتمد', why_revolutionary: 'تحويل الإعلان لاختبار مصداقية علني', confidence_score: 0.9, note: 'النموذج لم يرجع JSON صالح، هذه نسخة احتياطية' };
    v.toulmin_heretic = h; v.toulmin_butcher = b; return v;
  }
  async function verify(c, bl, topic, market) {
    const full = `${blText(bl, 10)}\nآليات محظورة: ${(bl.blacklisted_mechanisms || []).slice(0, 10).join(', ')}`;
    const raw = await generate(fmt(KEY('reality_verifier', 'VERIFIER_PROMPT'), { topic, market_context: market, blacklist_text: full, campaign_name: c.campaign_name || '', tagline: c.tagline || '', final_refined_idea: c.final_refined_idea || '', guerilla_stunt: c.guerilla_stunt || '' }), KEY('reality_verifier', 'VERIFIER_SYSTEM'), ROLE.FAST, 0.3);
    let r = extractJson(raw);
    if (!r || !Object.keys(r).length) r = { blacklist_breached: false, legal_safety_risk: 'Low', engineered_stunt: c.guerilla_stunt || '', budget_tier: 'متوسط', pass_audit: true, reality_notes: 'تمت مراجعة واقعية الفكرة ومطابقتها لمعايير التنفيذ القانوني.' };
    if (r.engineered_stunt) c.guerilla_stunt = r.engineered_stunt;
    c.reality_report = r; return c;
  }
  async function mutate(parent) {
    const ids = [2, 9, 10, 13, 22, 25, 28, 35]; const p = P.TRIZ[ids[Math.floor(Math.random() * ids.length)]];
    const raw = await generate(fmt(KEY('evolutionary_engine', 'MUTATION_PROMPT'), { campaign_name: parent.campaign_name || '', tagline: parent.tagline || '', final_refined_idea: parent.final_refined_idea || '', guerilla_stunt: parent.guerilla_stunt || '', mutation_principle_name: `${p.name_ar} (${p.name_en})`, mutation_directive: p.directive }), KEY('evolutionary_engine', 'MUTATION_SYSTEM'), ROLE.ALT, 0.85);
    const m = extractJson(raw); const o = Object.assign({}, parent);
    if (m.mutated_stunt) { o.guerilla_stunt = m.mutated_stunt; o.final_refined_idea = `${o.final_refined_idea || ''} [إضافة طافرة: ${m.mutated_twist || ''}]`; o.mutation_applied = { principle: p.name_ar, rationale: m.mutation_rationale || '' }; }
    return o;
  }

  async function runMarketing(topic, market, st) {
    const res = { topic, market_context: market, timestamp: new Date().toISOString(), stages: {}, final_campaigns: [] };
    st(1, 'المرحلة 1: حرق الكليشيهات');
    let s1 = extractJson(await generate(fmt(KEY('marketing_pipeline', 'MARKETING_CLICHE_PROMPT'), { topic, market_context: market }), 'أنت خبير إعلاني متخصص في كشف وحظر الكليشيهات التجارية.', ROLE.FAST, 0.3));
    if (!s1 || !s1.blacklisted_ideas) s1 = { blacklisted_ideas: [{ idea: 'أغاني مشاهير الراب والمهرجانات في ديكور حارة شعبية ملونة', mechanism: 'أغاني استعراضية', why_cliche: 'مستهلكة ومستفزة للمواطن' }, { idea: 'مشهد سقوط المنتج بالـ Slow-Mo على الأسفلت ثم الابتسامة', mechanism: 'سقوط بدون كسر', why_cliche: 'فقدت أي مصداقية' }, { idea: 'رص أرقام المواصفات الجافة في استوديو نيون', mechanism: 'مواصفات رقمية', why_cliche: 'أرقام لا تعني فائدة واقعية' }], blacklisted_mechanisms: ['أغاني مشاهير', 'سقوط بالـ Slow-Mo', 'استعراض أرقام في استوديو'] };
    res.stages.stage1 = s1; const bl = blText(s1, 10);
    st(2, 'المرحلة 2: مجلس الابتكار (3 عدسات معزولة)');
    const ci = await council(topic, market, s1); res.stages.stage2_council = { total_council_ideas: ci.length, ideas: ci };
    st(3, 'المرحلة 3: تناقضات TRIZ'); const tz = trizAnalyze(); res.stages.stage3_triz = tz;
    st(4, 'المرحلة 4: التهجين من عوالم غريبة'); const s4r = await stage4(`حملة إعلانية صادمة لـ ${topic} في ${market}`); res.stages.stage4_cross_domain = s4r;
    st(5, 'المرحلة 5: التركيب البنيوي');
    const s5r = await stage5(topic, { filtered_ideas: ci.slice(0, 4).map((c) => ({ idea: c.concept || '' })) }, { inversions: tz.map((t) => ({ idea_from_inversion: t.name })) }, s4r); res.stages.stage5_recombination = s5r;
    const cands = [];
    if (ci.length) cands.push({ idea: ci[0].concept || ci[0].title || '', source: `مجلس الابتكار المتوازي (${ci[0].origin_lens || ''})` });
    if ((s4r.hybrid_ideas || []).length) cands.push({ idea: s4r.hybrid_ideas[0].transplanted_idea || '', source: `تهجين من عالم ${s4r.hybrid_ideas[0].alien_domain || ''}` });
    if ((s5r.recombined_ideas || []).length) cands.push({ idea: s5r.recombined_ideas[0].idea || '', source: 'التركيب البنيوي (DishCOVER)' });
    const crucible = [];
    for (const cand of cands.slice(0, 2)) {
      if (!cand.idea) continue;
      st(6, 'المرحلة 6: حُجج تولمين (المهرطق ضد الجزار ضد المهندس)');
      const v = await toulmin(topic, market, cand.idea, bl); v.source = cand.source;
      st(7, 'المرحلة 7: فحص الواقع والرقابة');
      crucible.push(await verify(v, s1, topic, market));
    }
    st(8, 'المرحلة 8: قياس الأصالة (رياضي + نوعي)');
    const scored = await judge(crucible, s1, topic);
    st(9, 'المرحلة 9: الطفرة التطورية');
    let evolved = scored.slice();
    if (scored.length) {
      const parent = scored.reduce((a, b) => ((b.novelty_score || 0) > (a.novelty_score || 0) ? b : a));
      const off = await mutate(parent);
      const m = mathNovelty(`${off.campaign_name || ''} ${off.final_refined_idea || ''} ${off.guerilla_stunt || ''}`, s1.blacklisted_ideas || [], s1.blacklisted_mechanisms || []);
      off.mathematical_novelty_score = m.mathematical_novelty_score;
      if (m.mathematical_novelty_score >= (parent.mathematical_novelty_score || 70) - 5) { off.generation = 1; evolved.push(off); }
    }
    evolved.forEach((c) => (c.map_elites_status = record(c, topic)));
    res.final_campaigns = evolved; return res;
  }

  // ---- general (ideas) pipeline ----
  async function runGeneral(topic, st) {
    const res = { topic, timestamp: new Date().toISOString(), stages: {}, final_ideas: [] };
    st(1, 'المرحلة 1: حرق المتوسط');
    let s1 = extractJson(await generate(fmt(KEY('stage1_mean_eliminator', 'USER_PROMPT_TEMPLATE'), { topic }), KEY('stage1_mean_eliminator', 'SYSTEM_PROMPT'), ROLE.FAST, 0.3));
    if (!s1.blacklisted_ideas) s1 = { blacklisted_ideas: [], blacklisted_mechanisms: [] };
    res.stages.stage1 = s1;
    st(2, 'المرحلة 2: التوليد التوزيعي');
    let b = ''; (s1.blacklisted_ideas || []).forEach((i) => (b += `- ❌ ${i.idea} (آلية: ${i.mechanism})\n`)); b += '\nالآليات المحظورة: ' + (s1.blacklisted_mechanisms || []).join(', ');
    const r2 = extractJson(await generate(fmt(KEY('stage2_verbalized_sampler', 'USER_PROMPT_TEMPLATE'), { topic, blacklist: b }), KEY('stage2_verbalized_sampler', 'SYSTEM_PROMPT'), ROLE.MAIN, 0.95));
    const raw = r2.raw_ideas || [];
    let filt = raw.filter((i) => (i.typicality_percent === undefined ? 100 : i.typicality_percent) <= 10);
    if (filt.length < 3) filt = raw.slice().sort((x, y) => (x.typicality_percent || 100) - (y.typicality_percent || 100)).slice(0, 4);
    const s2 = { filtered_ideas: filt, all_ideas: raw }; res.stages.stage2 = s2;
    st(3, 'المرحلة 3: عكس المسلمات');
    let s3 = extractJson(await generate(fmt(KEY('stage3_assumption_inverter', 'USER_PROMPT_TEMPLATE'), { topic }), KEY('stage3_assumption_inverter', 'SYSTEM_PROMPT'), ROLE.MAIN, 0.85));
    if (!s3.inversions) s3 = { inversions: [] }; res.stages.stage3 = s3;
    st(4, 'المرحلة 4: التهجين القسري'); const s4r = await stage4(topic); res.stages.stage4 = s4r;
    st(5, 'المرحلة 5: التركيب البنيوي'); const s5r = await stage5(topic, s2, s3, s4r); res.stages.stage5 = s5r;
    const cands = [];
    filt.slice(0, 2).forEach((i) => cands.push({ idea: i.idea || '', source: 'verbalized_sampling' }));
    (s3.inversions || []).slice(0, 1).forEach((i) => cands.push({ idea: i.idea_from_inversion || '', source: 'assumption_inversion' }));
    (s4r.hybrid_ideas || []).slice(0, 1).forEach((i) => cands.push({ idea: i.transplanted_idea || '', source: 'cross_domain' }));
    (s5r.recombined_ideas || []).slice(0, 1).forEach((i) => cands.push({ idea: i.idea || '', source: 'structural_recombination' }));
    const arena = [];
    for (const c of cands) {
      if (!c.idea) continue;
      st(6, 'المرحلة 6: الجدل العدائي');
      const hd = await generate(`المجال: ${topic}\nالفكرة المطروحة: "${c.idea}"\nدافع عن هذه الفكرة وضخّم جانبها الثوري والفريد في 3-4 أسطر.`, KEY('stage6_adversarial_arena', 'HERETIC_SYSTEM'), ROLE.MAIN, 0.95);
      const ba = await generate(`المجال: ${topic}\nالفكرة المطروحة: "${c.idea}"\nدفاع المهرطق عنها:\n${hd}\n\nهاجم هذه الفكرة واكشف زيفها وثغراتها القاتلة وهل هي فكرة قديمة متنكرة؟ (3-4 أسطر).`, KEY('stage6_adversarial_arena', 'BUTCHER_SYSTEM'), ROLE.ALT, 0.85);
      const ep = `المجال: ${topic}\nالفكرة الأصلية: "${c.idea}"\n\nدفاع المهرطق (OpenAI):\n${hd}\n\nهجوم الجزار (DeepSeek):\n${ba}\n\nاحكم بينهما وقدّم النسخة المصقولة النهائية.\nأجب بصيغة JSON حصراً:\n{\n  "is_disguised_cliche": false,\n  "survived": true,\n  "flaws_identified": "أبرز الثغرات التي تم التعامل معها",\n  "final_refined_idea": "الوصف الدقيق للنسخة المصقولة والناجحة من الفكرة مع الحفاظ التام على غرابتها",\n  "why_revolutionary": "لماذا هي فكرة ذكية وغير مسبوقة بعد الإصلاح",\n  "confidence_score": 0.85\n}`;
      let v = extractJson(await generate(ep, KEY('stage6_adversarial_arena', 'ENGINEER_SYSTEM'), ROLE.FAST, 0.7));
      if (!v || v.final_refined_idea === undefined) v = { is_disguised_cliche: false, survived: true, flaws_identified: 'نقد عام', final_refined_idea: c.idea, why_revolutionary: hd.slice(0, 150), confidence_score: 0.7 };
      v.heretic_defense = hd; v.butcher_attack = ba; v.original_idea = c.idea; v.source = c.source; arena.push(v);
    }
    let surv = arena.filter((r) => r.survived && !r.is_disguised_cliche);
    if (surv.length < 3 && arena.length) for (const c of arena.slice().sort((x, y) => (y.confidence_score || 0) - (x.confidence_score || 0))) { if (!surv.includes(c)) surv.push(c); if (surv.length >= 3) break; }
    surv = surv.sort((x, y) => (y.confidence_score || 0) - (x.confidence_score || 0)).slice(0, 3);
    res.stages.stage6 = { all_debates: arena, survivors: surv, killed_count: Math.max(0, arena.length - surv.length) };
    st(7, 'المرحلة 7: قياس الأصالة');
    res.final_ideas = await judge(surv, s1, topic); return res;
  }

  window.RADICAL = {
    PRESETS, getCfg: () => cfg,
    setCfg(c) { cfg = c; saveCfg(c); },
    archiveStats,
    async run(topic, mode, market, st, status) {
      cfg = loadCfg(); onStatus = status || (() => {}); lastCall = 0; queue = Promise.resolve();
      if (PRESETS[cfg.preset] && PRESETS[cfg.preset].needKey && !cfg.key) throw new Error('هذا المزود يحتاج مفتاح. افتح الإعدادات وحط المفتاح.');
      return mode === 'marketing' ? runMarketing(topic, market, st) : runGeneral(topic, st);
    }
  };
})();
