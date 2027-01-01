"use strict";
// Transcript text is untrusted: it is only ever inserted with textContent.
const $ = (id) => document.getElementById(id);
const audio = $("audio");
const MINOR_SHARE = 0.03;
let meeting = null;
let head = [];
let lines = [];
let objectUrl = null;

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const colour = (speaker) => `var(--s${Number(speaker) % 6})`;

function seek(seconds) {
  audio.currentTime = Math.max(0, seconds - 0.5);
  audio.play().catch(() => {});
}

function track(label) {
  const row = el("div", undefined, "row");
  const bar = el("div", undefined, "track");
  bar.addEventListener("click", (event) => {
    const box = bar.getBoundingClientRect();
    seek((event.clientX - box.left) / box.width * meeting.duration);
  });
  const cursor = el("span", undefined, "head");
  cursor.style.left = "0%";
  bar.append(cursor);
  head.push(cursor);
  row.append(el("span", label), bar);
  $("timeline").append(row);
  return bar;
}

function place(bar, start, end, className, background, title) {
  const span = el("span", undefined, className);
  span.style.left = `${start / meeting.duration * 100}%`;
  if (end !== null) span.style.width = `${(end - start) / meeting.duration * 100}%`;
  if (background) span.style.background = background;
  if (title) span.title = title;
  bar.append(span);
  return span;
}

function timeline() {
  $("timeline").replaceChildren();
  head = [];
  const marks = track("Items");
  for (const [items, kind, key] of [[meeting.decisions, "decision", "decision"], [meeting.actions, "action", "task"]]) {
    for (const item of items) {
      if (item.start === null) continue;
      place(marks, item.start, null, `mark ${kind}`, null, item[key]).addEventListener("click", (event) => {
        event.stopPropagation();
        seek(item.start);
      });
    }
  }
  // Diarization often splits off tiny extra "speakers"; they share one row.
  const talk = new Map(meeting.speakers.map((s) => [s, 0]));
  for (const t of meeting.turns) talk.set(t.speaker, talk.get(t.speaker) + t.end - t.start);
  const total = [...talk.values()].reduce((a, b) => a + b, 0);
  const minor = meeting.speakers.filter((s) => talk.get(s) < total * MINOR_SHARE);
  const rows = meeting.speakers.filter((s) => !minor.includes(s)).map((s) => [`Speaker ${s}`, [s]]);
  if (minor.length) rows.push(["Other", minor]);
  for (const [label, speakers] of rows) {
    const bar = track(label);
    for (const turn of meeting.turns.filter((t) => speakers.includes(t.speaker))) {
      place(bar, turn.start, turn.end, "turn", colour(turn.speaker));
    }
  }
}

function itemList(target, items, text, details) {
  target.replaceChildren();
  if (!items.length) target.append(el("li", "None found.", "note"));
  const byTime = [...items].sort((a, b) => (a.start ?? Infinity) - (b.start ?? Infinity));
  for (const item of byTime) {
    const li = el("li");
    const meta = el("div", undefined, "meta");
    if (item.start !== null) {
      const play = el("button", `▶ ${clock(item.start)}`);
      play.addEventListener("click", () => seek(item.start));
      meta.append(play);
    } else {
      meta.append(el("span", "quote not found in audio"));
    }
    meta.append(...details(item).filter(Boolean).map((d) => el("span", d)));
    li.append(el("div", item[text]), meta, el("blockquote", item.evidence));
    target.append(li);
  }
}

function transcript() {
  $("transcript").replaceChildren();
  lines = meeting.utterances.map((u) => {
    const line = el("div", undefined, "line");
    const name = el("strong", `Speaker ${u.speaker}`);
    name.style.color = colour(u.speaker);
    line.append(el("time", clock(u.start)), name, el("span", u.text));
    line.addEventListener("click", () => seek(u.start));
    $("transcript").append(line);
    return line;
  });
}

function show(view, audioSource, speechSource) {
  meeting = view;
  audio.src = audioSource;
  $("speech").src = speechSource;
  $("summary").textContent = view.summary;
  $("meeting").hidden = false;
  timeline();
  itemList($("decisions"), view.decisions, "decision", (d) => [d.decided_by]);
  itemList($("actions"), view.actions, "task", (a) => [a.owner && `Owner: ${a.owner}`, a.deadline && `Due: ${a.deadline}`]);
  transcript();
}

audio.addEventListener("timeupdate", () => {
  if (!meeting) return;
  const now = audio.currentTime;
  for (const cursor of head) cursor.style.left = `${now / meeting.duration * 100}%`;
  let current = -1;
  meeting.utterances.forEach((u, i) => { if (u.start <= now) current = i; });
  lines.forEach((line, i) => {
    const on = i === current;
    if (on && !line.classList.contains("now")) {
      const box = $("transcript");
      box.scrollTop = line.offsetTop - lines[0].offsetTop - box.clientHeight / 3;
    }
    line.classList.toggle("now", on);
  });
});

async function open(id, button) {
  const view = await (await fetch(`data/${id}.json`)).json();
  for (const other of $("meetings").children) other.removeAttribute("aria-current");
  button?.setAttribute("aria-current", "true");
  show(view, `data/${view.audio}`, `data/${view.speech}`);
}

async function loadExamples() {
  const index = await (await fetch("data/index.json")).json();
  for (const id of index) {
    const button = el("button", `Meeting ${id}`);
    button.addEventListener("click", () => open(id, button));
    $("meetings").append(button);
  }
  if (index.length) await open(index[0], $("meetings").children[0]);
}

// Upload and microphone need the local server; a static copy of the page hides them.
fetch("api/health").then((r) => { $("local").hidden = !r.ok; }).catch(() => {});

$("analyse").addEventListener("click", async () => {
  const file = $("file").files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  $("analyse").disabled = true;
  $("status").textContent = "Working. A long meeting takes several minutes.";
  try {
    const response = await fetch("api/analyse", { method: "POST", body });
    if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || `Error ${response.status}`);
    const view = await response.json();
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    for (const other of $("meetings").children) other.removeAttribute("aria-current");
    show(view, objectUrl, view.speech_data);
    $("status").textContent = "Done.";
  } catch (error) {
    $("status").textContent = `Failed: ${error.message}`;
  } finally {
    $("analyse").disabled = false;
  }
});

const worklet = `registerProcessor("tap", class extends AudioWorkletProcessor {
  process(inputs) { if (inputs[0][0]) this.port.postMessage(inputs[0][0].slice()); return true; }
});`;
let live = null;

function release(session) {
  session.stream?.getTracks().forEach((t) => t.stop());
  session.context?.close();
  session.stream = session.context = null;
}

function reset(session) {
  release(session);
  if (live !== session) return;
  live = null;
  $("record").textContent = "Start microphone";
  $("record").disabled = false;
}

async function startLive() {
  const session = {};
  live = session;
  $("live").textContent = "Loading the model…";
  $("record").disabled = true;
  try {
    const url = new URL(`api/live?seconds=${$("chunk").value}`, location.href);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    session.socket = new WebSocket(url);
    session.socket.addEventListener("close", () => reset(session));
    await new Promise((ready, failed) => {
      session.socket.addEventListener("message", ready, { once: true });
      session.socket.addEventListener("close", () => failed(new Error("server closed the connection")), { once: true });
    });
    session.socket.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.text) $("live").textContent += `${message.text} `;
    });
    session.stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
    session.context = new AudioContext({ sampleRate: 16000 });
    const module = URL.createObjectURL(new Blob([worklet], { type: "text/javascript" }));
    await session.context.audioWorklet.addModule(module);
    URL.revokeObjectURL(module);
    const tap = new AudioWorkletNode(session.context, "tap");
    tap.port.onmessage = (event) => {
      if (session.socket.readyState === WebSocket.OPEN) session.socket.send(event.data);
    };
    session.context.createMediaStreamSource(session.stream).connect(tap);
    $("live").textContent = "";
    $("record").textContent = "Stop";
    $("record").disabled = false;
  } catch (error) {
    session.socket?.close();
    reset(session);
    $("live").textContent = `Failed: ${error.message}`;
  }
}

$("record").addEventListener("click", () => {
  if (!live) return startLive();
  release(live);
  $("record").disabled = true;
  live.socket.send("stop");
});

loadExamples();
