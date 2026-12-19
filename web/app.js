"use strict";
const $ = (s) => document.querySelector(s),
  video = $("video"),
  spec = new Image();
let transfer;
let ar = localStorage.lynxLang === "ar",
  report = null,
  job = "",
  playingLoop = -1,
  caption = true,
  body = false,
  uploading = false,
  stage = "",
  serial = 0;
const t = (s) => (s || "").split("|")[ar ? 1 : 0] || s?.split("|")[0] || "";
let labels = {},
  bones = [],
  trunkLinks = [],
  polylines = [],
  links = [];
const atlas = fetch("/model.json")
  .then((response) => response.json())
  .then((data) => {
    ({ labels, bones, trunkLinks = [], polylines, links } = data);
  });
let displayFrames,
  pathKeys,
  manual = 0,
  animation,
  switchStart = 0,
  switchFrom = 0;
function ease(v) {
  return v * v * (3 - 2 * v);
}
function between(frame, key) {
  const n = pathKeys.sample[frame],
    i = Math.floor(n),
    f = n - i,
    a = displayFrames[i]?.[key],
    b = displayFrames[i + 1]?.[key];
  if (!a || !b) return f < 0.5 ? a : b;
  return a.map((p, j) =>
    p && b[j] ? p.map((x, k) => x + (b[j][k] - x) * f) : f < 0.5 ? p : b[j],
  );
}
function switchView() {
  body = !body;
  switchFrom = manual;
  switchStart = performance.now();
  cancelAnimationFrame(animation);
  function update(now) {
    if (!report) return;
    const u = Math.min(1, Math.max(0, (now - switchStart) / 430));
    manual = switchFrom + (Number(body) - switchFrom) * ease(u);
    draw();
    if (u < 1) animation = requestAnimationFrame(update);
  }
  animation = requestAnimationFrame(update);
}
const tr = (key) => t(labels[key] || "—");
const stamp = (n) =>
  [Math.floor(n / 60), Math.floor(n % 60)]
    .map((v) => String(v).padStart(2, "0"))
    .join(":") +
  "." +
  String(Math.floor(100 * n) % 100).padStart(2, "0");
function localize() {
  document.documentElement.lang = ar ? "ar" : "en";
  document.documentElement.dir = ar ? "rtl" : "ltr";
  document
    .querySelectorAll("[data-t]")
    .forEach((n) => (n.textContent = t(n.dataset.t)));
  $("#lang").textContent = ar ? "English" : "العربية";
  $("#stage").textContent = tr(stage);
  if (report) {
    eventButtons();
    drawPlot();
    draw();
  }
}
fetch("/capabilities")
  .then((response) => response.json())
  .then(({ face, voting }) => {
    $("#votingMode").hidden = !voting;
    if (!face) return;
    const features = $("#features");
    features.dataset.t =
      "Compare ear position, eye shape and body movement with the sound of each meow.|قارن وضع الأذنين وشكل العينين وحركة الجسم بصوت كل مواء.";
    features.textContent = t(features.dataset.t);
  });
$("#lang").onclick = () => {
  ar = !ar;
  localStorage.lynxLang = ar ? "ar" : "en";
  localize();
};
function progress(key, p) {
  stage = key;
  $("#stage").textContent = tr(key);
  $("#pct").textContent = p + "%";
  $("progress").value = p;
}
function clearJob(id) {
  if (id)
    fetch("/jobs/" + id, {
      method: "DELETE",
      headers: { "X-Lynx": "1" },
      keepalive: true,
    }).catch(() => {});
}
function reset() {
  ++serial;
  transfer?.abort();
  uploading = false;
  report = null;
  playingLoop = -1;
  body = false;
  manual = 0;
  cancelAnimationFrame(animation);
  video.pause();
  video.removeAttribute("src");
  video.load();
  spec.removeAttribute("src");
  clearJob(job);
  job = "";
  displayFrames = null;
  pathKeys = null;
  history.replaceState(null, "", location.pathname);
  $("#review").hidden = true;
  $("#home").hidden = false;
  $("#drop").hidden = false;
  $("#working").hidden = true;
  $("#file").value = "";
  if (document.fullscreenElement) document.exitFullscreen();
}
$("#reset").onclick = $("#cancel").onclick = reset;
async function analyze(file) {
  if (!file || uploading) return;
  const token = ++serial;
  uploading = true;
  $("#error").textContent = "";
  try {
    if (file.size > 1073741824) throw Error("limit");
    $("#drop").hidden = true;
    $("#working").hidden = false;
    $("#uploadName").textContent = file.name;
    progress("upload", 0);
    transfer = new AbortController();
    const post = await fetch("/jobs", {
      signal: transfer.signal,
      method: "POST",
      headers: { "X-Lynx": "1", "Content-Type": "application/octet-stream" },
      body: file,
    });
    if (!post.ok)
      throw Error(
        post.status === 429 ? "busy" : post.status === 413 ? "limit" : "decode",
      );
    const id = (await post.json()).id;
    if (token !== serial) {
      clearJob(id);
      return;
    }
    job = id;
    const root = "/jobs/" + id + "/";
    while (true) {
      const j = await (await fetch("/jobs/" + id)).json();
      if (token !== serial) return;
      if (j.status === "error") throw Error(j.error);
      if (j.status === "ready") break;
      if (!j.status) throw Error("offline");
      progress(
        j.progress >= 86 ? "sound" : j.progress >= 12 ? "vision" : j.status,
        j.progress,
      );
      await new Promise((resolve) => setTimeout(resolve, 450));
      if (token !== serial) return;
    }
    await review(root, token, file.name);
  } catch (e) {
    if (token === serial) {
      reset();
      $("#error").textContent = tr(labels[e.message] ? e.message : "offline");
    }
  }
}
async function review(root, token, name) {
  const [r, motion] = await Promise.all([
    fetch(root + "report.json").then((r) => r.json()),
    fetch(root + "motion.json").then((r) => r.json()),
    atlas,
  ]);
  if (token !== serial) return;
  pathKeys = motion;
  report = r;
  displayFrames = r.frames.map((f, i) => ({
    ...f,
    face: motion.bridges[i] || f.face,
    tailPath: f.tailAxis || f.tailEstimate,
  }));
  uploading = false;
  $("#home").hidden = true;
  $("#review").hidden = false;
  window.scrollTo(0, 0);
  $(".desk").classList.toggle("landscape", r.width / r.height > 1.1);
  $("#filename").textContent = name;
  $("#meta").textContent =
    r.width + " × " + r.height + "   /   " + stamp(r.duration);
  $("#seek").max = r.duration;
  $("#seek").value = 0;
  $("#save").onclick = () => {
    let a = document.createElement("a");
    a.href = root + "report.json";
    a.download = "LYNX-report.json";
    a.click();
  };
  if (r.wave.length) spec.src = root + "spectrum.png";
  $("#speed").value = "1";
  video.src = root + "clip.mp4";
  localize();

  history.replaceState(null, "", "#review=" + job);
}
$("#browse").onclick = () => $("#file").click();
$("#file").onchange = (e) => analyze(e.target.files[0]);
for (const name of ["dragenter", "dragover", "dragleave", "drop"])
  window.addEventListener(name, (e) => {
    e.preventDefault();
    $("#drop").classList.toggle(
      "hover",
      ["dragenter", "dragover"].includes(name),
    );
    if (name === "drop" && !report) analyze(e.dataTransfer.files[0]);
  });
const cyan = "#83edff",
  amber = "#ffca77";
function model(r, frame) {
  const points = between(frame, "face"),
    tail = between(frame, "tailPath"),
    regions = between(frame, "legRegions"),
    joints = between(frame, "poseNodes") || between(frame, "bones");
  const opacity = pathKeys.visible[frame],
    poseOpacity = joints?.[3] && joints[4] ? 1 : opacity,
    faceOpacity = pathKeys.face[frame] * (1 - manual);
  const camera = pathKeys.auto[frame].map(
    (x, i) => x + (pathKeys.body[frame][i] - x) * manual,
  );
  const focus = pathKeys.focus[frame] * (1 - manual),
    facial = focus > 0.5;

  const c = $("#mesh"),
    g = c.getContext("2d", { willReadFrequently: true }),
    m = $("#marks"),
    w = report.width,
    h = report.height;
  if (m.width !== w || m.height !== h) {
    m.width = w;
    m.height = h;
  }
  const z = m.getContext("2d");
  z.clearRect(0, 0, w, h);
  g.fillStyle = "#08151e";
  g.fillRect(0, 0, 700, 622);
  function path(a, col, width = 1, ctx = g) {
    if (!a.every(Boolean)) return;
    ctx.beginPath();
    for (const p of a) ctx.lineTo(...p);
    ctx.strokeStyle = col;
    ctx.lineWidth = width;
    ctx.stroke();
  }
  function dot([x, y], size, col, ctx = g) {
    ctx.beginPath();
    ctx.arc(x, y, size, 0, Math.PI * 2);
    ctx.fillStyle = "#041521";
    ctx.fill();
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.6;
    ctx.stroke();
  }

  function drawTail(axis, ctx) {
    ctx.save();
    if (r.tailEstimate) ctx.setLineDash([10, 6]);
    path(axis, "#07131c", 7, ctx);
    path(axis, r.tailTracked ? cyan : amber, 4, ctx);
    ctx.restore();
  }

  function drawPose(nodes, ctx, areas) {
    const inferred = new Set([
      ...(r.inferredJoints || []),
      ...(r.trackedJoints || []),
    ]);
    const links = bones.slice(ctx === z ? 4 : 0);
    if (nodes[17] && trunkLinks.length) {
      links.splice(
        links.findIndex(([i, j]) => i === 3 && j === 4),
        1,
        ...trunkLinks,
      );
      if (inferred.has(3) || inferred.has(4)) {
        inferred.add(17);
        inferred.add(18);
      }
    }
    const visible = links.filter(
      ([i, j]) => nodes[i] && nodes[j] && !(j >= 19 && areas?.[j - 19]),
    );
    if (areas && nodes[3] && nodes[4]) {
      const violet = "#d3acff";
      const rotation = Math.atan2(
        nodes[4][1] - nodes[3][1],
        nodes[4][0] - nodes[3][0],
      );
      ctx.save();
      for (const [k, p] of areas.entries()) {
        if (!p || !areas[k ^ 1]) continue;
        const [x, y] = p,
          mate = areas[k ^ 1];
        const radius = Math.min(
          36,
          Math.max(7, 0.18 * Math.hypot(mate[0] - x, mate[1] - y)),
        );
        const root = nodes[k < 2 ? 3 : 4];
        const link = [root, p.map((v, j) => v + (root[j] - v) * 0.3)];
        path(link, "#08111d", 4, ctx);
        path(link, violet, 2, ctx);
        ctx.beginPath();
        ctx.ellipse(x, y, radius * 1.35, radius, rotation, 0, Math.PI * 2);
        ctx.fillStyle = "#a465ff38";
        ctx.fill();
        ctx.setLineDash([6, 4]);
        for (const [color, width] of [
          ["#140f21", 4],
          [violet, 2],
        ]) {
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }
      ctx.restore();
    }
    const mint = "#68ebaa";
    for (const [i, j] of visible) path([nodes[i], nodes[j]], "#041521", 6, ctx);
    for (const [i, j] of visible) {
      const estimated = j >= 19 || inferred.has(i) || inferred.has(j);
      path([nodes[i], nodes[j]], estimated ? mint : cyan, j >= 19 ? 2 : 3, ctx);
    }
    for (const k of new Set(visible.flat())) {
      dot(
        nodes[k],
        k >= 17 ? 3 : 5,
        k >= 19 || inferred.has(k) ? mint : amber,
        ctx,
      );
    }
  }

  if (video.readyState >= 2) {
    const [x, y, X, Y] = pathKeys.box[frame];
    z.globalAlpha = opacity;
    let length = Math.min(X - x, Y - y) * 0.102;
    for (let i of [1, -1])
      for (let j of [1, -1]) {
        const l = i === 1 ? x + 5 : X - 5,
          d = j === 1 ? y + 5 : Y - 5;
        const a = [
          [l + i * length, d],
          [l, d],
          [l, d + j * length],
        ];
        path(a, "#142d39", 6, z);
        path(a, cyan, 3, z);
      }
    if (joints) {
      z.globalAlpha = poseOpacity * 0.95;
      z.save();
      if (r.face && joints.length > 17 && joints.slice(0, 3).every(Boolean)) {
        const [a, b, nose] = joints;
        const radius = 0.88 * Math.hypot(a[0] - b[0], a[1] - b[1]);
        const center = nose.map((v, i) => (v + a[i] + b[i]) / 3);
        z.beginPath();
        z.rect(0, 0, w, h);
        z.moveTo(center[0] + radius, center[1]);
        z.arc(...center, radius, 0, Math.PI * 2);
        z.clip("evenodd");
      }
      drawPose(joints, z, regions);
      z.restore();
    }
    if (tail) {
      z.globalAlpha = pathKeys.tail[frame];
      drawTail(tail, z);
    }
    const scale = Math.exp(camera[2]),
      dx = 350 - camera[0] * scale,
      dy = 318 - camera[1] * scale;
    const map = (p) => p && [p[0] * scale + dx, p[1] * scale + dy];
    g.save();
    g.beginPath();
    g.ellipse(350, 318, 309, 270, 0, 0, 2 * Math.PI);
    g.clip();
    g.drawImage(video, dx, dy, w * scale, h * scale);
    const scan = g.getImageData(0, 0, 700, 622),
      s = scan.data;
    for (let i = 0; i < s.length; i += 4) {
      let lum = 0.25 * s[i] + 0.65 * s[i + 1] + 0.1 * s[i + 2];
      const edge =
        Math.abs(s[i + 1] - (s[i + 5] ?? s[i + 1])) +
        Math.abs(s[i + 1] - (s[i + 2801] ?? s[i + 1]));
      if (lum < 22 && edge < 5) continue;
      lum *= ((i / 2800) | 0) % 3 === 0 ? 0.37 : 0.56;
      s[i] = lum * 0.22 + edge * 0.7;
      s[i + 1] = lum * 0.96 + edge * 1.1;
      s[i + 2] = lum * 1.23 + edge * 1.3;
    }
    g.putImageData(scan, 0, 0);
    g.restore();
    g.save();
    if (points && faceOpacity > 0.001) {
      g.globalAlpha = faceOpacity;
      const a = points.map(map);
      links.forEach((line) =>
        path(
          line.map((i) => a[i]),
          "#a8edf699",
          1.25,
        ),
      );
      polylines.forEach((line, i) =>
        path(
          line.map((n) => a[n]),
          i < 2 || i === 5 ? amber : "#eeffff",
          2.4,
        ),
      );
      a.forEach((p, i) =>
        dot(
          p,
          [24, 29, 0, 17].includes(i) ? 4 : 2.55,
          [24, 29, 0, 17].includes(i) ? amber : "#bcf8ff",
        ),
      );
      for (let pair of [
        [4, 5],
        [8, 9],
      ])
        dot(
          a[pair[0]].map((x, i) => (x + a[pair[1]][i]) / 2),
          10,
          amber,
        );
    }
    if (joints && focus < 0.999) {
      g.globalAlpha = poseOpacity * (1 - focus);
      drawPose(joints.map(map), g, regions?.map(map));
      if (tail) {
        g.globalAlpha = pathKeys.tail[frame] * (1 - focus);
        drawTail(tail.map(map), g);
      }
    }
    g.restore();
  }
  for (let j = 0; j < 700; j += 35) {
    path(
      [
        [j, 0],
        [j, 622],
      ],
      "#69ccf01d",
    );
    path(
      [
        [0, j],
        [700, j],
      ],
      "#69ccf01d",
    );
  }
  for (let a = 0; a < 120; a++) {
    const phi = (a * Math.PI) / 60;
    path(
      [1, 1 + (a % 5 ? 0.016 : 0.045)].map((k) => [
        350 + 309 * k * Math.cos(phi),
        318 + 270 * k * Math.sin(phi),
      ]),
      "#578ba0",
      1.4,
    );
  }
  $("#track").textContent = !r.count
    ? t("Searching|جارٍ البحث")
    : facial
      ? !r.face
        ? t("Reacquiring|استعادة التتبّع")
        : t("Face · 48 points|الوجه · ٤٨ نقطة")
      : t("Body pose|وضعية الجسم");
  $("#modelnote").textContent = !r.count
    ? tr("none")
    : facial && !r.face
      ? t("Estimated view|عرض تقديري")
      : facial && r.face
        ? (r.faceSupported ? tr("corroborated") + " · " : "") +
          t("Eye tilt  |ميل العينين  ") +
          r.tilt +
          "°"
        : r.bones.filter(Boolean).length +
          " / 17 " +
          t("pose points|نقطة من نموذج الجسم") +
          (r.inferredJoints?.some((j) => j === 3 || j === 4) &&
          r.poseNodes?.[17]
            ? " · " + tr("torsoEstimate")
            : "") +
          (r.trackedJoints?.length
            ? " · " + r.trackedJoints.length + t(" tracked| بالحركة")
            : "");
  $("#mode").textContent = body ? t("Auto|تلقائي") : t("Body|الجسم");
  $("#mode").disabled = !report.frames.some((f) => f.face);
}
let shownCall, shownLanguage;
const titleCase = (s) => s[0].toUpperCase() + s.slice(1);
function pitchText(e) {
  const p = e.pitch;
  return p.startHz === null
    ? tr("unclear")
    : tr(e.tone) +
        "  ·  " +
        (ar
          ? "من " + p.startHz + " إلى " + p.endHz + " هرتز"
          : p.startHz + " → " + p.endHz + " Hz");
}
const seconds = (value) => value.toFixed(2) + t(" s| ث");
const callNumber = (i) => "M" + String(i + 1).padStart(2, "0");
function showSequence(e) {
  const seq = report.sequences?.[e.sequence];
  $("#sequence").hidden = !seq;
  if (!seq) return;
  const reading = seq[ar ? "ar" : "en"];
  const patterns = {
    pair: "Two calls|نداءان",
    regular: "Evenly spaced calls|نداءات بفواصل متقاربة المدة",
    closer: "Shortening pauses|فواصل تتناقص",
    variable: "Unevenly spaced calls|نداءات بفواصل متفاوتة",
  };
  $("#rhythm").textContent =
    t("Call sequence|تسلسل المواء") + "  ·  " + t(patterns[seq.rhythm]);
  $("#sequenceTitle").textContent = reading.title;
  $("#sequenceReason").textContent = reading.reason;
  $("#sequenceNote").textContent = reading.note;
  const context = $("#bodyContext");
  context.replaceChildren();
  const header = context.insertRow();
  for (const label of [
    "Body cues|مؤشرات الجسم",
    "Before calls|قبل المواء",
    "During calls|أثناء المواء",
  ]) {
    const th = element("th", t(label));
    th.scope = "col";
    header.append(th);
  }
  for (const [key, label] of [
    ["posture", "Posture|الوضعية"],
    ["movement", "Motion|الحركة"],
    ["tail", "Tail|الذيل"],
  ]) {
    const row = context.insertRow();
    const heading = element("th", t(label));
    heading.scope = "row";
    row.append(heading);
    for (const cues of [seq.before, seq.during]) {
      const cell = row.insertCell();
      if (key === "posture" && !cues.posture) {
        cell.textContent =
          cues.movingOnFeet >= 3
            ? t("Moving on foot|حركة على الأقدام")
            : tr("partial");
      } else if (key === "tail" && cues.tailSamples) {
        const replay = element(
          "button",
          t("View tail|عرض الذيل") + " · " + tr(cues.tail || "unknown"),
        );
        const detail =
          seconds(cues.tailTime) +
          " · " +
          cues.tailSamples +
          t(" samples| عينات");
        replay.title = detail;
        replay.setAttribute("aria-label", replay.textContent + " · " + detail);
        replay.onclick = () => {
          video.pause();
          seek(cues.tailTime);
          if (!body) switchView();
          video.scrollIntoView({ block: "center", behavior: "smooth" });
        };
        cell.append(replay);
      } else {
        cell.textContent = tr(
          cues[key] || (key === "tail" ? "tailMissing" : "unknown"),
        );
        cell.classList.toggle("missing", !cues[key]);
      }
    }
  }
  const row = $("#cadence");
  row.replaceChildren();
  for (let i = seq.first; i <= seq.last; i++) {
    if (i > seq.first) {
      const pause = seq.gaps[i - seq.first - 1];
      const gap = element("span", seconds(pause));
      gap.style.flexGrow = pause;
      gap.setAttribute("aria-label", t("Pause |وقفة ") + seconds(pause));
      row.append(gap);
    }
    const call = report.events[i];
    const button = element("button");
    button.style.flexGrow = call.duration;
    button.append(
      callNumber(i),
      element("bdi", tr(call.tone)),
      element("bdi", seconds(call.duration)),
    );
    button.setAttribute("aria-current", String(call === e));
    button.onclick = () => jump(i);
    row.append(button);
  }
}
function voteSummary(vote) {
  if (!vote.agreement) return tr("roleVoteUnavailable");
  if (vote.agreement === 1) return tr("roleVoteSplit");
  return tr("voteCount") + " " + vote.agreement + "/3";
}
function showVoting(vote) {
  $("#voting").hidden = !vote;
  if (!vote) return;
  const { votes, visual, leader, possibleContact, audioMatch } = vote;
  const result = $("#voteResult");
  result.textContent = possibleContact
    ? tr("roleContact")
    : tr("voteUncertain");
  result.classList.toggle("supported", possibleContact);
  $("#voteMatch").replaceChildren(element("bdi", voteSummary(vote)));
  if (audioMatch)
    $("#voteMatch").append(
      element("span", tr("voteAudioMatch") + " · " + tr(audioMatch)),
    );
  const ballots = $("#ballots");
  ballots.replaceChildren();
  for (const [key, name] of [
    ["yamnet", "YAMNet"],
    ["perch", "Perch v2"],
    ["acoustic", t("Acoustics|خصائص الصوت")],
  ]) {
    const row = element("div");
    row.classList.toggle("aligned", !!leader && votes[key] === leader);
    row.append(element("bdi", name), element("b", tr(votes[key])));
    ballots.append(row);
  }
  const signals = $("#signals");
  signals.replaceChildren();
  const frontal = visual.frontalJawSamples >= 2;
  for (const [key, icon, name, value] of [
    [
      "face",
      "jaw",
      "Frontal mouth samples|عينات الفم الأمامية",
      String(visual.frontalJawSamples),
    ],
    ["earsEyes", "cat", "Ears|الأذنان", tr(visual.ears)],
    ["earsEyes", "face", "Eyes|العينان", tr(visual.eyes)],
    ["tail", "tail", "Tail|الذيل", tr(visual.tail)],
    ["posture", "posture", "Posture|الوضعية", tr(visual.posture)],
    ["movement", "motion", "Motion|الحركة", tr(visual.movement)],
  ]) {
    const cell = element("div");
    const caution = visual.caution.includes(icon === "cat" ? "ears" : key);
    const support =
      visual.support.includes(key) ||
      (key === "face" && frontal) ||
      (visual.support.includes("steadyFace") &&
        ["face", "motion"].includes(icon));
    cell.classList.toggle("supported", support);
    cell.classList.toggle("caution", caution);
    cell.append(
      labelWithIcon(icon, t(name)),
      element("b", (caution ? "! " : support ? "✓ " : "") + value),
    );
    signals.append(cell);
  }
}
function showObservations(e) {
  const a = e.acoustics;
  $("#observations").hidden = !a;
  $("#why").classList.toggle("noScores", !a);
  if (a) {
    const levels = $("#levels");
    levels.replaceChildren();
    for (const [label, value, cutoff, warning] of [
      ["Call score|درجة المواء", a.callScore, 0.18, a.callScore < 0.18],
      ["Speech|كلام بشري", a.speechScore, 0.7, a.speechScore > 0.7],
      ["Music|موسيقى", a.musicScore, 0.65, a.musicScore > 0.65],
    ]) {
      const row = element("div");
      const meter = element("div");
      meter.className = "level";
      meter.style.setProperty("--amount", 100 * value + "%");
      meter.style.setProperty("--cutoff", 100 * cutoff + "%");
      meter.title = t("Decision threshold |عتبة القرار ") + cutoff.toFixed(2);
      meter.setAttribute("role", "img");
      meter.setAttribute("aria-label", meter.title);
      row.classList.toggle("warning", warning);
      row.append(
        element("span", t(label)),
        meter,
        element("bdi", value.toFixed(2)),
      );
      levels.append(row);
    }
    $("#contrast").replaceChildren(
      t("Band contrast|تباين شدة الصوت"),
      element("bdi", a.bandContrastDb.toFixed(1) + t(" dB| ديسيبل")),
    );
  }
  const cues = $("#cues");
  cues.replaceChildren();
  const cue = (name, label) => cues.append(labelWithIcon(name, label));
  cue("sound", tr(e.source));
  if (a) {
    cue(
      "jaw",
      a.jawSamples === 1
        ? t("1 jaw sample|عينة واحدة لفتح الفم")
        : a.jawSamples + t(" jaw samples| عينات لفتح الفم"),
    );
    if (a.visualCandidate)
      cue("jaw", t("Jaw movement · review only|حركة الفم · للمراجعة فقط"));
    if (a.backgroundMusic) cue("sound", t("Music nearby|موسيقى في الخلفية"));
    if (a.speechScore > 0.7)
      cue("sound", t("Possible speech overlap|احتمال تداخل كلام بشري"));
  }
  if (e.frontMouthFrames)
    cue(
      "face",
      e.frontMouthFrames === 1
        ? t("1 front-facing sample|عينة أمامية واحدة")
        : e.frontMouthFrames + t(" front-facing samples| عينات أمامية"),
    );
  if (e.body && !e.voting) {
    if (e.body.posture) cue("posture", tr(e.body.posture));
    if (e.body.movement) cue("motion", tr(e.body.movement));
    cue("tail", t("Tail · |الذيل · ") + tr(e.body.tail || "tailMissing"));
  }
  if (e.previousContactGap != null)
    cue("sound", t("After |بعد ") + seconds(e.previousContactGap));
}
function showEvidence(e) {
  $("#why").hidden = !e;
  if (!e || (shownCall === e && shownLanguage === ar)) return;
  const p = e.pitch,
    index = report.events.indexOf(e);
  const item = $("#events").children[index];
  $("#events [aria-current]")?.removeAttribute("aria-current");
  item.setAttribute("aria-current", "true");
  shownCall = e;
  shownLanguage = ar;
  showVoting(e.voting);
  showSequence(e);
  // Keep the selected call visible without moving the video vertically.
  for (const button of [item, $("#cadence [aria-current=true]")]) {
    if (!button || !button.offsetWidth) continue;
    const strip = button.parentElement;
    const x =
      button.getBoundingClientRect().left - strip.getBoundingClientRect().left;
    if (x < 0 || x + button.offsetWidth > strip.clientWidth)
      strip.scrollLeft += x + (button.offsetWidth - strip.clientWidth) / 2;
  }
  $("#callID").textContent =
    callNumber(index) +
    " · " +
    t("Estimated pitch|النغمة المقدّرة") +
    " · " +
    seconds(e.duration);
  $("#pitchRange").textContent = pitchText(e);
  $("#wording").textContent =
    tr(e.line) + "   ·   " + tr("role" + titleCase(e.basis));
  showObservations(e);
  $("#reason").textContent =
    e.interpretation?.[ar ? "ar" : "en"]?.explanation ??
    tr(e.basis) + (e.dialogue ? " " + tr("cue" + titleCase(e.tone)) : "");
  const coverage = Math.round(100 * p.coverage);
  const delta = $("#delta");
  delta.replaceChildren();
  if (p.semitones !== null) {
    const shift = element(
      "bdi",
      (p.semitones > 0 ? "+" : "") + p.semitones.toFixed(2),
    );
    shift.dir = "ltr";
    delta.append(shift, t(" semitones  ·  | نصف بُعد  ·  "));
  }
  delta.append(coverage + t("% usable windows|٪ من العينات صالحة"));
  const c = $("#contour"),
    g = c.getContext("2d"),
    v = p.trace.filter((x) => x != null);
  g.clearRect(0, 0, c.width, c.height);
  if (!v.length) {
    g.fillStyle = cyan;
    g.textAlign = "center";
    g.font = "24px sans-serif";
    g.fillText(tr("unclear"), 320, 78);
    return;
  }
  const hi = Math.max(...v),
    lo = Math.min(...v),
    pad = Math.max(15, (hi - lo) * 0.15);
  const y = (f) => 120 - (100 * (f - lo + pad)) / (hi - lo + 2 * pad);
  g.textAlign = "right";
  g.font = "21px monospace";
  g.fillStyle = "#a5becf";
  for (const f of new Set([hi, lo])) {
    g.fillText(f, 61, y(f) + 6);
    g.fillStyle = "#244152";
    g.fillRect(75, y(f), 550, 2);
    g.fillStyle = "#a5becf";
  }
  for (let i = 1; i < 3; i++) {
    g.fillStyle = "#1d3748";
    g.fillRect(75 + (i * 550) / 3, 0, 2, 140);
  }
  let prev = false;
  p.trace.forEach((f, i) => {
    if (f === null) {
      prev = false;
      return;
    }
    const x = 75 + (550 * (p.offsetMs + i * p.stepMs)) / (e.duration * 1000);
    if (prev) {
      g.beginPath();
      g.moveTo(...prev);
      g.lineTo(x, y(f));
      g.strokeStyle = cyan;
      g.lineWidth = 3;
      g.stroke();
    }
    g.beginPath();
    g.arc(x, y(f), 3.7, 0, 7);
    g.fillStyle = amber;
    g.fill();
    prev = [x, y(f)];
  });
}

$("#goWhy").onclick = () => {
  video.pause();
  $("#why").scrollIntoView({ block: "center", behavior: "smooth" });
};
function element(tag, text) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  return node;
}
function graphic(view, path) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const shape = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", view);
  svg.setAttribute("aria-hidden", "true");
  shape.setAttribute("d", path);
  svg.append(shape);
  return svg;
}
const glyphs = {
  cat: "M3 4 9 7Q12 6 15 7L21 4V14Q19 21 12 21T3 14ZM8 12h1m6 0h1m-5 4 1 1 1-1",
  face: "M2 12Q12 -1 22 12Q12 25 2 12ZM15 12A3 3 0 1 1 9 12A3 3 0 1 1 15 12",
  torso: "M4 13 10 9 20 11M4 10V16M10 6V12M15 7V13M20 8V14",
  posture: "M3 6 7 11 18 10 21 6M7 11 6 19H4M18 10 16 15 19 19H17",
  zones: "M10 12a4 6 0 1 1-8 0 4 6 0 1 1 8 0M22 12a4 6 0 1 1-8 0 4 6 0 1 1 8 0",
  legs: "M6 4 11 10 7 19H3M14 4 19 10 15 19H11",
  tail: "M3 18C18 23 23 9 17 5 12 2 9 8 13 10",
  sound: "M3 10V14M7 7V17M12 3V21M17 7V17M21 10V14",
  jaw: "M2 12Q12 1 22 12Q12 25 2 12ZM2 12H22",
  motion: "M3 7H13M6 12H21L17 8M21 12 17 16M2 17H10",
};
function labelWithIcon(name, text) {
  const span = element("span");
  span.className = "cue";
  span.append(graphic("0 0 24 24", glyphs[name]), text);
  return span;
}
// Use the midpoint between samples, just like the nearest-frame overlay.
// Merge consecutive readings so even long clips only need one path per row.
function coverageRow(key, label, hasReading) {
  const { frames, duration } = report;
  const row = element("div");
  row.className = "lane " + key;
  const rail = element("div");
  const edge = (i) =>
    i === 0
      ? 0
      : i === frames.length
        ? 1000
        : Math.min(1000, (500 * (frames[i - 1].t + frames[i].t)) / duration);
  let d = "",
    count = 0;
  for (let i = 0; i < frames.length; ) {
    if (!frames[i].count || !hasReading(frames[i])) {
      i++;
      continue;
    }
    const start = i++;
    while (i < frames.length && frames[i].count && hasReading(frames[i])) i++;
    count += i - start;
    const left = edge(start).toFixed(2);
    d += `M${left} 0H${edge(i).toFixed(2)}V1H${left}Z`;
  }
  const path = graphic("0 0 1000 1", d);
  path.setAttribute("preserveAspectRatio", "none");
  rail.append(path);
  const pct = (100 * count) / frames.length;
  const value = element(
    "bdi",
    pct > 0 && pct < 1 ? "<1%" : Math.round(pct) + "%",
  );
  value.title = count + " / " + frames.length;
  row.classList.toggle("empty", !count);
  row.append(
    labelWithIcon(key === "estimate" ? "tail" : key, t(label)),
    rail,
    value,
  );
  return row;
}
function showCoverage() {
  const { frames, duration, events } = report;
  const seen = frames.some((f) => f.count);
  $("#sampleCount").textContent = seen
    ? frames.length + t(" samples| عينة")
    : tr("none");
  $("#coverage").hidden = !seen;
  const matches = $("#matches");
  matches.hidden = !events.length;
  const count = events.filter((e) => e.source === "matched").length;
  matches.replaceChildren(
    labelWithIcon("jaw", t("Mouth matches|تزامن الفم")),
    element("bdi", count + " / " + events.length),
  );
  if (!seen) return;
  coverageSeek.max = duration;
  coverageSeek.step = 1 / 30;
  $("#probe").hidden = true;
  $("#lanes").replaceChildren(
    coverageRow("cat", "Cat visible|ظهور القطة", (f) => f.count),
    coverageRow("face", "Face|الوجه", (f) => f.face),
    coverageRow(
      "torso",
      "Torso|الجذع",
      (f) => f.poseNodes?.[17] || (f.bones?.[3] && f.bones[4]),
    ),
    coverageRow(
      "posture",
      "Posture|الوضعية",
      (f) => f.posture && f.posture !== "partial",
    ),
    coverageRow("legs", "Leg track|تتبّع الأرجل", (f) => {
      const joints = f.poseNodes || f.bones;
      return (
        joints &&
        [5, 8, 11, 14].some((i) => joints[i] && joints[i + 1] && joints[i + 2])
      );
    }),
    coverageRow(
      "zones",
      "Leg estimates|تقدير مواضع الأرجل",
      (f) => f.legRegions,
    ),
    coverageRow("tail", "Tail direction|اتجاه الذيل", (f) => f.tail),
    coverageRow("estimate", "Tail estimate|تقدير الذيل", (f) => f.tailEstimate),
  );
  $("#axis").replaceChildren(
    ...Array.from({ length: 5 }, (_, i) => {
      const time = (duration * i) / 4;
      return element(
        "span",
        duration < 60 ? time.toFixed(1) + t(" s| ث") : stamp(time).slice(0, 5),
      );
    }),
  );
}
const coverageSeek = $("#coverageSeek");
coverageSeek.oninput = () => {
  video.pause();
  seek(+coverageSeek.value);
};
coverageSeek.onpointermove = (event) => {
  const box = coverageSeek.getBoundingClientRect();
  const u = Math.min(1, Math.max(0, (event.clientX - box.left) / box.width));
  const probe = $("#probe");
  probe.hidden = false;
  probe.style.left = 100 * u + "%";
  const label = probe.firstElementChild;
  label.textContent = stamp(report.duration * u);
  label.style.transform = "translateX(" + -100 * u + "%)";
};
coverageSeek.onpointerleave = () => ($("#probe").hidden = true);
function eventButtons() {
  const list = $("#events");
  list.replaceChildren();
  list.hidden = !report.events.length;
  showCoverage();
  const silent = !report.wave.some(Boolean);
  $("#scope span").hidden = silent;
  $("#hits").textContent = !report.wave.length
    ? t("No audio|لا مسار صوتي")
    : silent
      ? t("Silent audio|مسار صامت")
      : !report.events.length
        ? t("No calls detected|لم يُرصد مواء")
        : report.events.length + t(" possible calls| مواء محتمل");
  report.events.forEach((e, i) => {
    const b = element("button");
    b.append(
      callNumber(i),
      element("span", stamp(e.start)),
      labelWithIcon(e.source === "matched" ? "jaw" : "sound", tr(e.tone)),
    );
    b.title = tr(e.source);
    b.setAttribute(
      "aria-label",
      [callNumber(i), stamp(e.start), tr(e.source), tr(e.tone)].join(" · "),
    );
    b.onclick = () => jump(i);
    list.append(b);
  });
  $("#hits").hidden = silent;
  $("#plot").setAttribute("aria-label", $("#hits").textContent);
  $("#goWhy").hidden = !report.events.length;
  $("#loop").disabled = !report.events.length;
}
function drawPlot() {
  if (!report) return;
  let c = $("#plot"),
    g = c.getContext("2d"),
    w = c.width,
    h = c.height;
  g.fillStyle = "#06121d";
  g.fillRect(0, 0, w, h);
  if (!$("#hits").hidden && spec.naturalWidth) g.drawImage(spec, 0, 73, w, 94);
  if ($("#hits").hidden) {
    g.fillStyle = "#244152";
    g.fillRect(0, 83, w, 2);
    g.font = "23px sans-serif";
    g.fillStyle = "#99b3c5";
    g.textAlign = "center";
    g.fillText($("#hits").textContent, w / 2, 125);
    g.textAlign = "left";
  }
  g.strokeStyle = "#75c8da";
  g.beginPath();
  report.wave.forEach((a, i) => {
    const x = (w * i) / report.wave.length,
      l = 28 * Math.sqrt(a / 255);
    g.moveTo(x, 36 - l);
    g.lineTo(x, 36 + l);
  });
  g.lineWidth = Math.max(1, w / Math.max(1, report.wave.length));
  g.stroke();
  g.font = "18px monospace";
  g.fillStyle = "#aecada";
  for (let i = 0; i < 8; i++)
    g.fillText(stamp((report.duration * i) / 8).slice(0, 5), (i * w) / 8, 188);
  report.events.forEach((e) => {
    let x = (w * e.start) / report.duration,
      l = (w * (e.end - e.start)) / report.duration;
    g.fillStyle = "#ffc57236";
    g.fillRect(x, 0, l, 167);
    g.fillStyle = amber;
    g.fillRect(x, 0, Math.max(3, l), 4);
  });
}
spec.onload = drawPlot;
function draw() {
  if (!report) return;
  const time = video.currentTime,
    frame = Math.min(pathKeys.sample.length - 1, Math.floor(time * 30 + 0.001));
  const r = report.frames[Math.round(pathKeys.sample[frame])];
  model(r, frame);
  const e = report.events.find((e) => e.start <= time && e.end >= time);
  const near = report.events.findLast(
    (e) => time >= e.start && time <= Math.max(e.end, e.start + 1.32),
  );
  $("#caption").hidden = !near || !caption;
  if (near) {
    $("#captionKind").textContent = near.dialogue
      ? t("Imagined dialogue|حوار تخيّلي")
      : t("Sound description|وصف الصوت");
    $("#caption strong").textContent = tr(near.line);
    $("#captionCues").textContent =
      tr("role" + titleCase(near.basis)) +
      " · " +
      tr(near.tone) +
      (near.voting && !["voteSplit", "voteUnavailable"].includes(near.basis)
        ? " · " + voteSummary(near.voting)
        : "");
  }
  const current =
    report.events.findLast((e) => e.start - 0.37 <= time) ?? report.events[0];
  showEvidence(current);
  $("#state").textContent = tr(e ? "calling" : r.state || "none");
  const rows = [
    ["Head tilt|ميل الرأس", r.face ? r.tilt + "°" : null],
    [
      "Ears · L / R|الأذنان · يسار ثم يمين",
      r.face
        ? r.ears
            .map(
              (a, i) =>
                tr(
                  r.earPose?.[i] ||
                    (a < 34 ? "upright" : a < 68 ? "out" : "sideways"),
                ) +
                " " +
                a +
                "°",
            )
            .join(" / ")
        : null,
    ],
    ["Eyes|العينان", tr(r.eyes)],
    ["Mouth|الفم", tr(r.mouth)],
    [
      "Posture|الوضعية",
      tr(
        r.posture === "partial" && r.poseNodes?.[17]
          ? r.inferredJoints?.some((j) => j === 3 || j === 4)
            ? "torsoEstimate"
            : "torsoOnly"
          : r.posture,
      ),
    ],
    ["Motion|الحركة", tr(r.movement)],
    [
      "Tail|الذيل",
      r.count
        ? tr(r.tail || r.tailHint || "tailMissing") +
          (r.tailEstimate ? " · " + tr("tailLikely") : "") +
          (r.tailTracked ? t(" · tracked| · تتبّع") : "")
        : null,
    ],
    [
      "Sound|الصوت",
      e
        ? tr(e.tone)
        : report.wave.length
          ? t("No call|لا مواء")
          : t("No audio|لا صوت"),
    ],
  ];
  $("#facts").innerHTML = rows
    .map(
      ([k, v]) =>
        "<div><span>" +
        t(k) +
        '</span><b dir="auto">' +
        (v || "—") +
        "</b></div>",
    )
    .join("");
  $("#evidence").style.color = !e && r.legRegions ? "#d3acff" : "";
  $("#evidence").textContent =
    !e && r.legRegions
      ? tr("legLegend")
      : e
        ? tr(e.source)
        : r.count > 1
          ? t("Multiple cats · one tracked|عدة قطط · تتبّع قطة واحدة")
          : r.face
            ? t("Angles relative to the screen|الزوايا نسبة إلى الشاشة")
            : r.count
              ? t("Face not resolved|لم تتضح ملامح الوجه")
              : tr("none");
  $("#pitch").textContent = e
    ? pitchText(e) + " · " + e.duration.toFixed(2) + " s"
    : "";
  $("#clock").textContent = stamp(time);
  $("#seek").value = time;
  coverageSeek.value = time;
  $("#playhead").style.left = (100 * time) / report.duration + "%";
  $("#scope i").style.left = (100 * time) / report.duration + "%";
  $("#play").textContent = video.paused ? t("Play|تشغيل") : t("Pause|إيقاف");
  $("#loop").setAttribute("aria-pressed", playingLoop >= 0);
  [...$("#events").children].forEach((el, k) =>
    el.setAttribute(
      "aria-pressed",
      report.events[k] === e || playingLoop === k,
    ),
  );
}
function playClip() {
  // Selecting a frame can pause the clip before a call replay has started.
  video.play().catch((error) => {
    if (error.name !== "AbortError") throw error;
  });
}
function jump(i) {
  if (playingLoop >= 0) playingLoop = i;
  video.currentTime = Math.max(0, report.events[i].start - 0.36);
  playClip();
}
function seek(time) {
  playingLoop = -1;
  video.currentTime = Math.min(report.duration, Math.max(0, time));
  draw();
}
function step(dir) {
  video.pause();
  seek((Math.floor(video.currentTime * 30 + 0.001) + dir + 0.08) / 30);
}
function toggle() {
  if (video.paused) playClip();
  else video.pause();
}
$("#cc").onclick = () => {
  caption = !caption;
  $("#cc").setAttribute("aria-pressed", caption);
  draw();
};
$("#mode").onclick = switchView;
$("#scope").onclick = (e) => {
  const box = $("#scope").getBoundingClientRect();
  seek((report.duration * (e.clientX - box.left)) / box.width);
};
$("#seek").oninput = (e) => seek(+e.target.value);
$("#speed").onchange = (e) => (video.playbackRate = +e.target.value);
$("#play").onclick = $("#source").onclick = toggle;
$("#back").onclick = () => step(-1);
$("#next").onclick = () => step(1);
$("#expand").onclick = () =>
  document.fullscreenElement
    ? document.exitFullscreen()
    : $("#review").requestFullscreen();
$("#loop").onclick = () => {
  if (playingLoop !== -1) playingLoop = -1;
  else {
    playingLoop = report.events.reduce(
      (k, e, i) =>
        Math.abs(e.start - video.currentTime) <
        Math.abs(report.events[k].start - video.currentTime)
          ? i
          : k,
      0,
    );
    jump(playingLoop);
  }
  draw();
};
window.onkeydown = (e) => {
  if (
    !report ||
    e.target.tagName === "SELECT" ||
    e.target === coverageSeek ||
    (e.code === "Space" && e.target.matches("summary, button"))
  )
    return;
  if (["Space", "ArrowLeft", "ArrowRight"].includes(e.code)) {
    e.preventDefault();
    if (e.code === "Space") toggle();
    else step(e.code === "ArrowLeft" ? -1 : 1);
  }
};
function tick() {
  if (!report || video.paused) return;
  if (
    playingLoop >= 0 &&
    video.currentTime >= report.events[playingLoop].end + 0.4
  )
    jump(playingLoop);
  draw();
  schedule();
}
let ticker;
function schedule() {
  if (ticker !== undefined) {
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(ticker);
    else cancelAnimationFrame(ticker);
  }
  ticker = video.requestVideoFrameCallback
    ? video.requestVideoFrameCallback(tick)
    : requestAnimationFrame(tick);
}
video.onplay = () => {
  schedule();
  draw();
};
video.onloadeddata = video.onseeked = video.onpause = draw;
video.onended = () => {
  if (playingLoop >= 0) jump(playingLoop);
};
localize();

const movieDialog = $("#movie");
let rendering = false;
function prepareMovie() {
  $("#download").hidden = true;
  $("#start").hidden = false;
  $("#stop").hidden = true;
  $("#dismiss").hidden = false;
  $("#outputLang").disabled = false;
  $("#renderProgress").hidden = true;
  $("#message").textContent = "";
}
$("#export").onclick = () => {
  prepareMovie();
  $("#outputLang").value = ar ? "ar" : "en";
  movieDialog.showModal();
};
$("#outputLang").onchange = prepareMovie;
$("#dismiss").onclick = () => movieDialog.close();
movieDialog.oncancel = (e) => {
  if (rendering) e.preventDefault();
};
$("#start").onclick = async () => {
  const lang = $("#outputLang").value,
    root = "/jobs/" + job,
    endpoint = root + "/export/" + lang;
  rendering = true;
  $("#start").hidden = $("#dismiss").hidden = $("#outputLang").disabled = true;
  $("#stop").hidden = $("#renderProgress").hidden = false;
  $("#stop").disabled = false;
  $("#renderProgress").value = 0;
  const send = (method) =>
    fetch(endpoint, { method, headers: { "X-Lynx": "1" } });
  $("#stop").onclick = async () => {
    $("#stop").disabled = true;
    try {
      await send("DELETE");
    } catch {
      $("#stop").disabled = false;
    }
  };
  try {
    $("#message").textContent = t("Preparing video…|جارٍ تجهيز الفيديو...");
    const response = await send("POST");
    if (!response.ok)
      throw Error(response.status === 409 ? "busy" : "internal");
    if (!(await response.json()).ready) {
      while (true) {
        const res = await fetch(root);
        if (!res.ok) throw Error("offline");
        const j = await res.json();
        if (j.render === -2) {
          prepareMovie();
          $("#message").textContent = t("Export cancelled.|أُلغي التصدير.");
          return;
        }
        if (j.render < 0) throw Error("internal");
        if (j.render === 100) break;
        $("#renderProgress").value = j.render;
        $("#message").textContent =
          t("Rendering locally  |جارٍ إنشاء الفيديو محليًا  ") + j.render + "%";
        await new Promise((resolve) => setTimeout(resolve, 450));
      }
    }
    prepareMovie();
    $("#start").hidden = true;
    $("#download").href = root + "/LYNX-" + lang + ".mp4";
    $("#download").download = "LYNX-" + lang + ".mp4";
    $("#download").hidden = false;
    $("#message").textContent = t("Your video is ready.|الفيديو جاهز للتنزيل.");
  } catch (e) {
    prepareMovie();
    $("#message").textContent =
      e.message === "busy"
        ? t("An export is already running.|يوجد تصدير قيد التنفيذ.")
        : t(
            "Could not export. Check disk space and try again.|تعذّر التصدير. تحقّق من مساحة التخزين وحاول مجددًا.",
          );
  } finally {
    rendering = false;
  }
};

async function resume() {
  const match = location.hash.match(/^#review=([a-f0-9]{32})$/);
  if (!match) return;
  job = match[1];
  const token = ++serial;
  uploading = true;
  try {
    const path = "/jobs/" + job;
    const response = await fetch(path);
    if (!response.ok) throw Error("expired");
    await review(path + "/", token, t("Resumed clip|الفيديو السابق"));
  } catch {
    job = "";
    reset();
    $("#error").textContent = t(
      "Session expired. Choose the video again.|انتهت الجلسة. اختر الفيديو مجددًا.",
    );
  }
}
resume();
