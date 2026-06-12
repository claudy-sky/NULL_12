// 스토리 그래프 무결성 + 도달 가능성 검증
import { readFileSync } from "node:fs";

// story.js 를 평가해 STORY 추출
const src = readFileSync("./js/story.js", "utf8");
const STORY = eval(src + "\n;STORY;");

const nodes = STORY.nodes;
const ids = new Set(Object.keys(nodes));
const errors = [];
const targets = new Set();

const checkTarget = (t, from) => {
  targets.add(t);
  if (t === "ending_route") return; // 라우터(엔진 처리)
  if (!ids.has(t)) errors.push(`[${from}] -> 존재하지 않는 노드: "${t}"`);
};

for (const [id, n] of Object.entries(nodes)) {
  if (n.router) continue;
  if (n.ending) continue; // 종료 노드
  const hasNext = typeof n.next === "string";
  const hasChoices = Array.isArray(n.choices) && n.choices.length > 0;
  if (!hasNext && !hasChoices) {
    errors.push(`[${id}] next 도 choices 도 없음 (막다른 노드)`);
  }
  if (hasNext) checkTarget(n.next, id);
  if (hasChoices) {
    n.choices.forEach((c, i) => {
      if (!c.label) errors.push(`[${id}] choice#${i} label 누락`);
      if (typeof c.next !== "string") errors.push(`[${id}] choice#${i} next 누락`);
      else checkTarget(c.next, `${id}.choice#${i}`);
    });
  }
}

// 시작 노드 존재
if (!ids.has(STORY.start)) errors.push(`start 노드 없음: ${STORY.start}`);

// 도달 가능성 (start 에서 BFS)
const reachable = new Set();
const queue = [STORY.start];
const route = (k) => ({}); // 라우터는 4개 엔딩 모두 가능하다고 가정
const endingTargets = ["end_jiwoo","end_dain","end_friend","end_growth"];
while (queue.length) {
  const id = queue.shift();
  if (reachable.has(id) || !ids.has(id)) continue;
  reachable.add(id);
  const n = nodes[id];
  if (!n) continue;
  if (typeof n.next === "string") {
    if (n.next === "ending_route") endingTargets.forEach(e=>queue.push(e));
    else queue.push(n.next);
  }
  if (Array.isArray(n.choices)) n.choices.forEach(c => {
    if (c.next === "ending_route") endingTargets.forEach(e=>queue.push(e));
    else queue.push(c.next);
  });
}
const unreachable = [...ids].filter(x => !reachable.has(x) && x !== "ending_route");
if (unreachable.length) errors.push(`도달 불가 노드: ${unreachable.join(", ")}`);

// 엔딩 4종 + endingList 일치
const endingKeysInNodes = Object.values(nodes).filter(n=>n.ending).map(n=>n.ending.key).sort();
const endingKeysInList = STORY.endingList.map(e=>e.key).sort();
if (JSON.stringify(endingKeysInNodes) !== JSON.stringify(endingKeysInList)) {
  errors.push(`엔딩 키 불일치: nodes=[${endingKeysInNodes}] list=[${endingKeysInList}]`);
}

console.log(`노드 수: ${ids.size}`);
console.log(`엔딩 수: ${endingKeysInNodes.length} (${endingKeysInNodes.join(", ")})`);
console.log(`도달 가능 노드: ${reachable.size}`);
if (errors.length === 0) {
  console.log("✅ 스토리 그래프 검증 통과 — 끊긴 분기/막다른 길/오타 없음");
} else {
  console.log("❌ 문제 발견:");
  errors.forEach(e => console.log("  - " + e));
  process.exitCode = 1;
}
