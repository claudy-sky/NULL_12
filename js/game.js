/* =========================================================================
 *  전학생, 봄 — Branching Romance  /  게임 엔진 (순수 JS, 빌드 없음)
 * ========================================================================= */

(() => {
  "use strict";

  /* ---------- 상수 ---------- */
  const BG = {
    path:      "assets/bg-path.png",
    classroom: "assets/bg-classroom.png",
    sunset:    "assets/bg-sunset.png"
  };
  const SPRITE_RAW = window.SPRITE_DATA || {};   // base64 원본(흰 배경)
  const PROCESSED = {};                           // 배경 제거된 dataURL 캐시
  const STAT_META = [
    { key: "jiwoo",     icon: "❤️", label: "지우",  cls: "stat-jiwoo" },
    { key: "dain",      icon: "💙", label: "다인",  cls: "stat-dain" },
    { key: "friend",    icon: "🌱", label: "우정",  cls: "stat-friend" },
    { key: "sincerity", icon: "⭐", label: "진심",  cls: "stat-sincerity" }
  ];
  const STAT_MAX = 10;            // HUD 바 표시용 최대치
  const TYPE_SPEED = 28;          // 타이프라이터 ms/글자
  const SAVE_KEY = "tsb_save_v1";
  const DEX_KEY  = "tsb_endings_v1";

  /* ---------- 상태 ---------- */
  let state = null;     // { node, vars, flags, name }
  let typing = false;   // 타이핑 진행 중?
  let typeTimer = null;
  let pendingNode = null;

  /* ---------- DOM ---------- */
  const $ = (s) => document.querySelector(s);
  const screens = {
    title:   $("#screen-title"),
    name:    $("#screen-name"),
    game:    $("#screen-game"),
    ending:  $("#screen-ending"),
    gallery: $("#screen-gallery")
  };
  const el = {
    bg: $("#bg-layer"),
    sprite: $("#sprite-layer"),
    hud: $("#hud"),
    speaker: $("#speaker"),
    text: $("#dialogue-text"),
    dialogue: $("#dialogue-box"),
    choices: $("#choices"),
    advance: $("#advance-indicator"),
    endTitle: $("#ending-title"),
    endBody: $("#ending-body"),
    endBg: $("#ending-bg"),
    endBadges: $("#ending-badges"),
    galleryList: $("#gallery-list"),
    nameInput: $("#name-input")
  };

  /* ---------- 도감(엔딩 컬렉션) 저장/로드 ---------- */
  const loadDex = () => {
    try { return JSON.parse(localStorage.getItem(DEX_KEY)) || []; }
    catch { return []; }
  };
  const unlockEnding = (key) => {
    const dex = loadDex();
    if (!dex.includes(key)) { dex.push(key); localStorage.setItem(DEX_KEY, JSON.stringify(dex)); }
  };

  /* ---------- 진행 저장/이어하기 ---------- */
  const saveGame = () => {
    if (state) localStorage.setItem(SAVE_KEY, JSON.stringify(state));
  };
  const hasSave = () => !!localStorage.getItem(SAVE_KEY);
  const loadSave = () => {
    try { return JSON.parse(localStorage.getItem(SAVE_KEY)); }
    catch { return null; }
  };

  /* ---------- 화면 전환 ---------- */
  const show = (name) => {
    Object.values(screens).forEach((s) => s.classList.remove("active"));
    screens[name].classList.add("active");
  };

  /* ---------- 배경/스프라이트 ---------- */
  const setBg = (key) => {
    const url = BG[key] || BG.classroom;
    if (el.bg.dataset.cur === url) return;
    el.bg.dataset.cur = url;
    el.bg.style.backgroundImage = `url("${url}")`;
    el.bg.classList.remove("kenburns"); void el.bg.offsetWidth; el.bg.classList.add("kenburns");
  };
  const setSprite = (key) => {
    if (!key || !SPRITE_RAW[key]) {
      el.sprite.classList.remove("show");
      el.sprite.dataset.cur = "";
      return;
    }
    if (el.sprite.dataset.cur === key) { el.sprite.classList.add("show"); return; }
    el.sprite.dataset.cur = key;
    el.sprite.classList.remove("show");
    void el.sprite.offsetWidth;
    el.sprite.src = PROCESSED[key] || SPRITE_RAW[key];
    requestAnimationFrame(() => el.sprite.classList.add("show"));
  };

  /* ---------- 스프라이트 흰 배경 제거 (가장자리 플러드필 + 밝기·채도 기준) ----------
     file:// 에서도 동작하도록 base64(data URI) 이미지를 canvas 에 그려 처리.
     배경 후보 = '아주 밝고(luma↑) 채도가 낮은(chroma↓) 픽셀'.
     창백한 피부(맨다리·얼굴)는 따뜻한 색조가 약간이라도 있어 chroma > 임계 → 보존.
     플러드필을 테두리에서만 시작하므로 옷 안쪽의 화이트(채도0)도 보존됨. */
  const chromaKey = (img) => {
    const w = img.naturalWidth, h = img.naturalHeight;
    if (!w || !h) return null;
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0);
    let id;
    try { id = ctx.getImageData(0, 0, w, h); }
    catch (e) { console.warn("getImageData 실패(taint):", e); return null; }
    const d = id.data;

    // 픽셀의 luma(밝기, 0~255)와 chroma(채도, max-min, 0~255)
    const luma = (o) => 0.299 * d[o] + 0.587 * d[o + 1] + 0.114 * d[o + 2];
    const chroma = (o) => {
      const r = d[o], g = d[o + 1], b = d[o + 2];
      return Math.max(r, g, b) - Math.min(r, g, b);
    };

    // '확실한 배경'(완전 투명화) 기준
    const HARD_LUMA = 230;     // 이보다 밝고…
    const HARD_CHROMA = 10;    // …이보다 무채색이면 → 완전 투명
    // '경계 영역'(반투명 페더) 기준
    const SOFT_LUMA = 200;     // 이보다 밝고…
    const SOFT_CHROMA = 28;    // …이보다 무채색이면 → 부분 투명

    const isHard = (o) => luma(o) >= HARD_LUMA && chroma(o) <= HARD_CHROMA;
    const isSoft = (o) => luma(o) >= SOFT_LUMA && chroma(o) <= SOFT_CHROMA;
    // 페더 가중치: 0(불변) ~ 1(완전 제거)
    const featherAlpha = (o) => {
      const L = luma(o), C = chroma(o);
      if (L < SOFT_LUMA || C > SOFT_CHROMA) return 0;
      const lt = Math.min(1, (L - SOFT_LUMA) / (HARD_LUMA - SOFT_LUMA));
      const ct = Math.min(1, (SOFT_CHROMA - C) / (SOFT_CHROMA - HARD_CHROMA));
      return Math.min(lt, ct);  // 둘 다 만족해야 강하게 제거
    };

    const visited = new Uint8Array(w * h);
    const stack = [];
    const seed = (x, y) => {
      const i = y * w + x;
      if (visited[i]) return;
      if (isSoft(i * 4)) { visited[i] = 1; stack.push(i); }
    };
    for (let x = 0; x < w; x++) { seed(x, 0); seed(x, h - 1); }
    for (let y = 0; y < h; y++) { seed(0, y); seed(w - 1, y); }

    while (stack.length) {
      const i = stack.pop();
      const o = i * 4;
      if (isHard(o)) {
        d[o + 3] = 0;
      } else {
        const t = featherAlpha(o);              // 0(보존)~1(완전제거)
        d[o + 3] = Math.round(d[o + 3] * (1 - t));
      }
      const x = i % w, y = (i / w) | 0;
      if (x > 0) seed(x - 1, y);
      if (x < w - 1) seed(x + 1, y);
      if (y > 0) seed(x, y - 1);
      if (y < h - 1) seed(x, y + 1);
    }
    ctx.putImageData(id, 0, 0);
    return c.toDataURL("image/png");
  };

  const preloadSprites = () => {
    Object.keys(SPRITE_RAW).forEach((key) => {
      const img = new Image();
      img.onload = () => {
        const url = chromaKey(img);
        if (url) {
          PROCESSED[key] = url;
          if (el.sprite.dataset.cur === key) el.sprite.src = url; // 이미 표시 중이면 갱신
        }
      };
      img.src = SPRITE_RAW[key];
    });
  };

  /* ---------- HUD ---------- */
  const buildHud = () => {
    el.hud.innerHTML = "";
    STAT_META.forEach((m) => {
      const row = document.createElement("div");
      row.className = "hud-row " + m.cls;
      row.innerHTML =
        `<span class="hud-icon">${m.icon}</span>` +
        `<span class="hud-label">${m.label}</span>` +
        `<span class="hud-track"><span class="hud-fill" data-key="${m.key}"></span></span>`;
      el.hud.appendChild(row);
    });
  };
  const updateHud = () => {
    STAT_META.forEach((m) => {
      const fill = el.hud.querySelector(`.hud-fill[data-key="${m.key}"]`);
      const pct = Math.max(0, Math.min(100, (state.vars[m.key] / STAT_MAX) * 100));
      if (fill) fill.style.width = pct + "%";
    });
  };

  /* ---------- 텍스트 처리 ---------- */
  const resolveText = (text) => {
    let t = text;
    if (t && typeof t === "object") {
      t = t[state.flags.tone] || Object.values(t)[0];
    }
    // {name} 치환
    return (t || "").replace(/\{name\}/g, state.name);
  };

  const typeText = (str) => {
    clearTimeout(typeTimer);
    el.text.textContent = "";
    typing = true;
    el.advance.classList.remove("show");
    let i = 0;
    const step = () => {
      if (i <= str.length) {
        el.text.textContent = str.slice(0, i);
        i++;
        typeTimer = setTimeout(step, TYPE_SPEED);
      } else {
        typing = false;
        onTypeDone();
      }
    };
    step();
  };
  const finishTyping = (str) => {
    clearTimeout(typeTimer);
    el.text.textContent = str;
    typing = false;
    onTypeDone();
  };
  const onTypeDone = () => {
    const node = pendingNode;
    if (node && node.choices) {
      renderChoices(node.choices);
    } else {
      el.advance.classList.add("show");
    }
  };

  /* ---------- 선택지 ---------- */
  const meetsRequire = (req) => {
    if (!req) return true;
    return Object.entries(req).every(([k, v]) => (state.vars[k] || 0) >= v);
  };
  const renderChoices = (choices) => {
    el.choices.innerHTML = "";
    choices.forEach((c) => {
      if (!meetsRequire(c.require)) return;
      const btn = document.createElement("button");
      btn.className = "choice-btn";
      btn.textContent = c.label;
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        applyChoice(c);
      });
      el.choices.appendChild(btn);
    });
    el.choices.classList.add("show");
  };
  const applyChoice = (c) => {
    if (c.effects) {
      Object.entries(c.effects).forEach(([k, v]) => {
        state.vars[k] = (state.vars[k] || 0) + v;
      });
    }
    if (c.set) Object.assign(state.flags, c.set);
    el.choices.classList.remove("show");
    el.choices.innerHTML = "";
    updateHud();
    goTo(c.next);
  };

  /* ---------- 엔딩 라우팅 ---------- */
  const pickEnding = () => {
    const order = ["jiwoo", "dain", "friend", "sincerity"]; // 동점 시 우선순위
    let best = order[0];
    order.forEach((k) => {
      if ((state.vars[k] || 0) > (state.vars[best] || 0)) best = k;
    });
    return { jiwoo: "end_jiwoo", dain: "end_dain", friend: "end_friend", sincerity: "end_growth" }[best];
  };

  /* ---------- 노드 이동 ---------- */
  const goTo = (id) => {
    let node = STORY.nodes[id];
    if (node && node.router) { id = pickEnding(); node = STORY.nodes[id]; }
    if (!node) { console.error("Unknown node:", id); return; }

    state.node = id;

    // 엔딩 노드?
    if (node.ending) {
      // 엔딩 진입 효과 반영을 위해 배경/스프라이트는 잠깐 보여주고 엔딩 화면으로
      if (node.effects) Object.entries(node.effects).forEach(([k, v]) => state.vars[k] = (state.vars[k]||0)+v);
      showEnding(node);
      localStorage.removeItem(SAVE_KEY); // 엔딩 도달 → 세이브 정리
      return;
    }

    if (node.effects) {
      Object.entries(node.effects).forEach(([k, v]) => state.vars[k] = (state.vars[k] || 0) + v);
      updateHud();
    }

    saveGame();

    setBg(node.bg);
    setSprite(node.sprite);
    el.speaker.textContent = node.who || "";
    el.speaker.classList.toggle("hidden", !node.who);

    pendingNode = node;
    typeText(resolveText(node.text));
  };

  /* ---------- 대화 진행 클릭 ---------- */
  const advanceClick = () => {
    const node = pendingNode;
    if (!node) return;
    if (typing) { finishTyping(resolveText(node.text)); return; }
    if (node.choices) return;            // 선택지 대기 중
    if (node.next) goTo(node.next);
  };

  /* ---------- 엔딩 화면 ---------- */
  const showEnding = (node) => {
    unlockEnding(node.ending.key);
    el.endBg.style.backgroundImage = `url("${BG[node.bg] || BG.sunset}")`;
    el.endTitle.textContent = node.ending.title;
    el.endBody.textContent = node.ending.body;
    renderBadges(el.endBadges);
    show("ending");
  };

  /* ---------- 배지/도감 ---------- */
  const renderBadges = (container) => {
    const dex = loadDex();
    container.innerHTML = "";
    STORY.endingList.forEach((e) => {
      const got = dex.includes(e.key);
      const b = document.createElement("div");
      b.className = "badge" + (got ? " got" : "");
      b.textContent = got ? e.title.split(" ")[0] : "🔒";
      b.title = got ? e.title : "???";
      container.appendChild(b);
    });
  };
  const renderGallery = () => {
    const dex = loadDex();
    el.galleryList.innerHTML = "";
    STORY.endingList.forEach((e) => {
      const got = dex.includes(e.key);
      const card = document.createElement("div");
      card.className = "gallery-card" + (got ? " got" : " locked");
      card.innerHTML =
        `<div class="gallery-title">${got ? e.title : "🔒 ???"}</div>` +
        `<div class="gallery-hint">${got ? e.hint : "아직 보지 못한 봄."}</div>`;
      el.galleryList.appendChild(card);
    });
    const cleared = dex.length, total = STORY.endingList.length;
    $("#gallery-progress").textContent = `${cleared} / ${total} 엔딩 수집`;
  };

  /* ---------- 새 게임 시작 ---------- */
  const startNew = (name) => {
    state = {
      node: STORY.start,
      vars: { jiwoo: 0, dain: 0, friend: 0, sincerity: 0 },
      flags: { tone: "honest" },
      name: (name && name.trim()) ? name.trim() : "나"
    };
    buildHud(); updateHud();
    show("game");
    el.choices.classList.remove("show"); el.choices.innerHTML = "";
    goTo(STORY.start);
  };
  const continueGame = () => {
    const s = loadSave();
    if (!s) return startNew("나");
    state = s;
    if (!state.flags) state.flags = { tone: "honest" };
    buildHud(); updateHud();
    show("game");
    goTo(state.node);
  };

  /* ---------- 벚꽃잎 ---------- */
  const spawnPetals = () => {
    const layer = $("#petals");
    if (!layer) return;
    const N = 16;
    for (let i = 0; i < N; i++) {
      const p = document.createElement("div");
      p.className = "petal";
      const size = 8 + Math.floor(Math.random() * 10);
      p.style.left = Math.random() * 100 + "vw";
      p.style.width = size + "px";
      p.style.height = size * 0.8 + "px";
      p.style.animationDuration = (7 + Math.random() * 8) + "s";
      p.style.animationDelay = (-Math.random() * 12) + "s";
      p.style.opacity = (0.4 + Math.random() * 0.5).toFixed(2);
      layer.appendChild(p);
    }
  };

  /* ---------- 이벤트 바인딩 ---------- */
  const bind = () => {
    // 타이틀 메뉴
    $("#btn-new").addEventListener("click", () => {
      el.nameInput.value = "";
      show("name");
      setTimeout(() => el.nameInput.focus(), 50);
    });
    $("#btn-continue").addEventListener("click", continueGame);
    $("#btn-gallery").addEventListener("click", () => { renderGallery(); show("gallery"); });

    // 이름 입력
    $("#btn-name-ok").addEventListener("click", () => startNew(el.nameInput.value));
    el.nameInput.addEventListener("keydown", (e) => { if (e.key === "Enter") startNew(el.nameInput.value); });
    $("#btn-name-back").addEventListener("click", () => show("title"));

    // 게임 화면 진행
    el.dialogue.addEventListener("click", advanceClick);
    $("#stage").addEventListener("click", (e) => {
      // 대화박스/선택지/메뉴 영역이 아니면 진행
      if (e.target.closest("#choices") || e.target.closest("#dialogue-box") || e.target.closest("#hud") || e.target.closest(".corner-menu")) return;
      advanceClick();
    });
    document.addEventListener("keydown", (e) => {
      if (!screens.game.classList.contains("active")) return;
      if (e.key === " " || e.key === "Enter") { e.preventDefault(); advanceClick(); }
    });
    $("#btn-to-title").addEventListener("click", () => { saveGame(); refreshTitle(); show("title"); });

    // 엔딩 화면
    $("#btn-ending-gallery").addEventListener("click", () => { renderGallery(); show("gallery"); });
    $("#btn-ending-title").addEventListener("click", () => { refreshTitle(); show("title"); });

    // 도감
    $("#btn-gallery-back").addEventListener("click", () => { refreshTitle(); show("title"); });
  };

  const refreshTitle = () => {
    const cont = $("#btn-continue");
    if (hasSave()) { cont.classList.remove("disabled"); cont.disabled = false; }
    else { cont.classList.add("disabled"); cont.disabled = true; }
  };

  /* ---------- init ---------- */
  window.addEventListener("DOMContentLoaded", () => {
    bind();
    preloadSprites();
    spawnPetals();
    refreshTitle();
    show("title");
  });
})();
