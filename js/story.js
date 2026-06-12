/* =========================================================================
 *  전학생, 봄 — Branching Romance  /  스토리 데이터
 *  변수: jiwoo(한지우 호감) · dain(서다인 호감) · friend(노을 우정) · sincerity(진심도)
 *  배경: path(벚꽃길/야외) · classroom(교실) · sunset(노을/감정씬)
 *  스프라이트: jiwoo · dain · noeul · null(독백)
 *  구조: 1막 첫날(공통) → 2막 봄학기(폴드백 에피소드) → 3막 벚꽃 엔딩(수렴 후 분기)
 * ========================================================================= */

const STORY = {
  start: "a1_00",

  nodes: {

    /* ===================== 1막 — 전학 첫날 (공통) ===================== */

    a1_00: {
      bg: "path", sprite: null, who: null,
      text: "3월. 벚꽃이 떨어지는 속도는 초속 5센티미터라고 누가 그랬다. 그 말이 사실이든 아니든, 지금 내 심장이 떨어지는 속도보다는 느릴 거다.",
      next: "a1_01"
    },
    a1_01: {
      bg: "path", sprite: null, who: null,
      text: "전학이라고 하면 다들 무슨 사연을 기대한다. 숨겨진 출생의 비밀이라든가, 재벌가의 음모라든가. …미안하지만 그런 거 없다. 그냥 아빠 회사가 옮겼을 뿐이다.",
      next: "a1_02"
    },
    a1_02: {
      bg: "path", sprite: "noeul", who: "???",
      text: "“야, 너지! 오늘 온다던 전학생!”",
      next: "a1_03"
    },
    a1_03: {
      bg: "path", sprite: "noeul", who: "노을",
      text: "“난 노을. 반장은 아닌데 반장보다 발이 넓어. 학교에서 궁금한 거 있으면 선생님 말고 나한테 물어봐. 정확도는 비슷한데 속도가 달라.”",
      next: "a1_intro_choice"
    },
    a1_intro_choice: {
      bg: "path", sprite: "noeul", who: "노을",
      text: "“근데 첫인상 중요한 거 알지? 이따 교실에서 자기소개… 어떻게 풀 거야?”",
      choices: [
        { label: "가볍게 웃기면서 분위기부터 푼다.", effects: { friend: 1 }, set: { tone: "wit" }, next: "a1_seat" },
        { label: "솔직하고 담백하게 간다.", effects: { sincerity: 1 }, set: { tone: "honest" }, next: "a1_seat" },
        { label: "“사실… 지금도 좀 떨려.”", effects: { friend: 1, sincerity: 1 }, set: { tone: "shy" }, next: "a1_seat" }
      ]
    },
    a1_seat: {
      bg: "classroom", sprite: null, who: null,
      text: { wit: "교실 문을 열었다. 가벼운 농담 한 줄에 반이 픽 웃었다. 나쁘지 않은 출발. 선생님이 창가 옆자리를 가리켰다.",
              honest: "교실 문을 열었다. 꾸미지 않은 인사에 아이들이 고개를 끄덕였다. 담백한 게 가끔 제일 세다. 선생님이 창가 옆자리를 가리켰다.",
              shy: "교실 문을 열었다. 떨리는 목소리가 솔직하게 새어 나왔고, 누군가 “귀엽다”며 웃었다. 선생님이 창가 옆자리를 가리켰다." },
      next: "a1_jiwoo_intro"
    },
    a1_jiwoo_intro: {
      bg: "classroom", sprite: "jiwoo", who: null,
      text: "옆자리엔 기타 케이스를 멘 여자애가 창밖만 보고 있었다. 내가 앉자 눈도 안 마주치고 한 마디.",
      next: "a1_jiwoo_hi"
    },
    a1_jiwoo_hi: {
      bg: "classroom", sprite: "jiwoo", who: "한지우",
      text: "“…어. 짐은 그쪽 사물함.” 끝. 정보 전달 효율 하나는 인정.",
      choices: [
        { label: "“그 기타, 직접 쳐?”", effects: { jiwoo: 2 }, next: "a1_jiwoo_r1" },
        { label: "“옆자리네. 잘 지내보자.”", effects: { jiwoo: 1 }, next: "a1_jiwoo_r2" },
        { label: "(말 걸지 않고 가만히 둔다.)", effects: {}, next: "a1_jiwoo_r3" }
      ]
    },
    a1_jiwoo_r1: {
      bg: "classroom", sprite: "jiwoo", who: "한지우",
      text: "처음으로 이쪽을 봤다. “…치긴 해. 잘은 못 하고.” 무뚝뚝한데, 케이스를 슬쩍 끌어안는 게 보였다. 들켰다는 표정.",
      next: "a1_lunch"
    },
    a1_jiwoo_r2: {
      bg: "classroom", sprite: "jiwoo", who: "한지우",
      text: "“어. 그래.” 시큰둥. 근데 ‘그래’ 뒤에 아주 작게 “…잘 부탁” 같은 게 묻어 있었다. 착각인가.",
      next: "a1_lunch"
    },
    a1_jiwoo_r3: {
      bg: "classroom", sprite: null, who: null,
      text: "굳이 말 걸지 않았다. 지우도 마찬가지였다. 이상하게 불편하지 않은 침묵. 가끔 침묵도 인사가 된다.",
      next: "a1_lunch"
    },
    a1_lunch: {
      bg: "classroom", sprite: "noeul", who: "노을",
      text: "점심시간. 노을이 나를 끌고 다니며 학교를 소개했다. “저긴 매점, 저긴 옥상—아 저기 온다, 우리 학교 공식 완벽인간.”",
      next: "a1_dain_intro"
    },
    a1_dain_intro: {
      bg: "classroom", sprite: "dain", who: "서다인",
      text: "“전학생이죠? 학생회장 서다인이에요. 학교 안내는 제가 맡았어요. 잘 부탁해요.” 흠잡을 데 없는 미소. …그런데 그 미소가 어딘가, 너무 잘 연습된 것 같았다.",
      choices: [
        { label: "“고마워. 근데 너 안 피곤해? 다 완벽하게 하려면.”", effects: { dain: 2 }, next: "a1_dain_r1" },
        { label: "“와, 진짜 친절하다. 인기 많겠다.”", effects: { dain: 1 }, next: "a1_dain_r2" },
        { label: "“괜찮아. 혼자서도 잘 찾아다닐게.”", effects: { sincerity: 1 }, next: "a1_dain_r3" }
      ]
    },
    a1_dain_r1: {
      bg: "classroom", sprite: "dain", who: "서다인",
      text: "미소가 0.5초쯤 멈췄다. “…그런 말, 처음 들어요.” 당황보다는 흥미. 완벽인간의 데이터에 없던 변수를 본 얼굴이었다.",
      next: "a1_end"
    },
    a1_dain_r2: {
      bg: "classroom", sprite: "dain", who: "서다인",
      text: "“후훗, 고마워요.” 완벽한 대답. 완벽해서, 오히려 아무것도 안 알려주는 대답.",
      next: "a1_end"
    },
    a1_dain_r3: {
      bg: "classroom", sprite: "dain", who: "서다인",
      text: "“독립적이네요. …좋아요, 그런 거.” 의외라는 듯 고개를 살짝 기울였다.",
      next: "a1_end"
    },
    a1_end: {
      bg: "sunset", sprite: null, who: null,
      text: "하굣길, 벚꽃이 가로등 아래로 떨어졌다. “내일 봐!” 노을이 손을 흔들었다. 이상하게 긴 하루였다. 그리고— 봄은 아직, 시작도 안 했다.",
      next: "a2_00"
    },

    /* ===================== 2막 — 봄학기 (폴드백) ===================== */

    a2_00: {
      bg: "classroom", sprite: null, who: null,
      text: "4월. 전학생 딱지는 어느새 떨어졌고, 나는 이 교실의 풍경이 됐다. 그런데 이상하지. 풍경 속에서 자꾸 두 사람한테만 초점이 맞는다.",
      next: "a2_rain_intro"
    },

    /* -- 에피소드 1: 비 오는 날 -- */
    a2_rain_intro: {
      bg: "path", sprite: null, who: null,
      text: "하굣길, 예고 없이 비가 쏟아졌다. 처마 밑으로 뛰어든 순간 보였다. 저쪽 처마엔 지우가, 그 옆엔 우산을 두 개나 든 다인이.",
      choices: [
        { label: "지우 쪽 처마로 간다.", effects: { jiwoo: 2 }, next: "a2_rain_jiwoo" },
        { label: "다인에게 우산을 부탁한다.", effects: { dain: 2 }, next: "a2_rain_dain" },
        { label: "그냥 비를 맞고 뛴다.", effects: { sincerity: 1, friend: 1 }, next: "a2_rain_solo" }
      ]
    },
    a2_rain_jiwoo: {
      bg: "path", sprite: "jiwoo", who: "한지우",
      text: "지우가 말없이 기타 케이스를 기울여 빗줄기를 막아줬다. “…기타 젖으면 안 돼서.” 변명이 어설펐다. “비 그치면… 한 곡 들려줄까. 요즘 연습한 거.” 마지막 말은 거의 안 들릴 만큼 작았다.",
      effects: { jiwoo: 1 },
      next: "a2_festival_intro"
    },
    a2_rain_dain: {
      bg: "path", sprite: "dain", who: "서다인",
      text: "다인이 우산 하나를 건넸다. 빗속에서 그녀의 얼굴은 학생회장이 아니라 그냥 열여덟 같았다. “가끔 우산을 두 개씩 들고 다녀요. 누구 주려는 건지… 사실 나도 잘 몰라요.”",
      effects: { dain: 1 },
      next: "a2_festival_intro"
    },
    a2_rain_solo: {
      bg: "path", sprite: "noeul", who: "노을",
      text: "비를 맞고 달리는데 노을이 우산을 들고 튀어나왔다. “야 이 미친—!” 결국 둘 다 우산 밖으로 반쯤 나와 깔깔 웃으며 뛰었다. 젖은 봄이 의외로 따뜻했다.",
      effects: { friend: 1 },
      next: "a2_festival_intro"
    },

    /* -- 에피소드 2: 학교 축제 -- */
    a2_festival_intro: {
      bg: "classroom", sprite: null, who: null,
      text: "5월, 학교 축제 준비 기간. 손이 모자란다며 양쪽에서 SOS가 왔다. 밴드부의 지우, 그리고 운영을 총괄하는 학생회의 다인. …그리고 “부스 차리자”며 눈을 반짝이는 노을.",
      choices: [
        { label: "밴드부 무대를 돕는다.", effects: { jiwoo: 2 }, next: "a2_fest_jiwoo" },
        { label: "학생회 운영을 돕는다.", effects: { dain: 2 }, next: "a2_fest_dain" },
        { label: "노을이랑 부스를 차린다.", effects: { friend: 2 }, next: "a2_fest_friend" }
      ]
    },
    a2_fest_jiwoo: {
      bg: "classroom", sprite: "jiwoo", who: "한지우",
      text: "무대 뒤, 평소 무뚝뚝하던 지우가 손끝을 떨고 있었다. “…사람 많은 거 사실 싫어해.” 그러다 픽 웃었다. “근데 오늘은, 한 사람만 보고 칠 거라서. 괜찮아.” 누구냐고는 차마 못 물었다.",
      effects: { jiwoo: 1, sincerity: 1 },
      next: "a2_misunderstand_intro"
    },
    a2_fest_dain: {
      bg: "classroom", sprite: "dain", who: "서다인",
      text: "다인은 모두에게 완벽한 회장이었다. 뒷정리까지 끝낸 새벽, 텅 빈 강당에서 그녀가 작게 말했다. “다들 날 ‘회장’으로만 봐. 그냥 서다인으로 봐준 사람은… 네가 처음일지도 몰라.”",
      effects: { dain: 1, sincerity: 1 },
      next: "a2_misunderstand_intro"
    },
    a2_fest_friend: {
      bg: "classroom", sprite: "noeul", who: "노을",
      text: "노을과 차린 솜사탕 부스는 기계가 터지면서 역대급으로 망했다. 설탕 범벅이 된 채로 우리는 바닥을 구르며 웃었다. “야, 이거 평생 얘깃거리다.” 망한 게 제일 재밌었다.",
      effects: { friend: 1, sincerity: 1 },
      next: "a2_misunderstand_intro"
    },

    /* -- 에피소드 3: 오해 사건 -- */
    a2_misunderstand_intro: {
      bg: "classroom", sprite: null, who: null,
      text: "축제 뒤풀이 사진 한 장이 SNS에 돌았다. 각도가 만든 ‘썸 사진’. 별것 아닌데, 별것이 됐다. 지우도 다인도 묘하게 거리를 뒀다. 막장 드라마면 여기서 따귀가 날아오겠지만— 다행히 여긴 현실이다.",
      choices: [
        { label: "한 명씩 찾아가 솔직하게 해명한다.", effects: { sincerity: 2 }, next: "a2_mis_honest" },
        { label: "변명 대신 행동으로 보여준다.", effects: { sincerity: 1, jiwoo: 1, dain: 1 }, next: "a2_mis_action" },
        { label: "노을에게 도움을 청한다.", effects: { friend: 2 }, next: "a2_mis_friend" }
      ]
    },
    a2_mis_honest: {
      bg: "classroom", sprite: null, who: null,
      text: "오해는 말로 푸는 거다. 한 명 한 명 찾아가 사실대로 말했다. 부끄럽지만 솔직하게. 신기하게도, 진심은 각도를 이긴다. 며칠 만에 공기가 다시 맑아졌다.",
      next: "a2_eve"
    },
    a2_mis_action: {
      bg: "classroom", sprite: null, who: null,
      text: "굳이 해명하지 않았다. 대신 평소처럼 행동했다. 시간이 증명하게 두는 것도 용기다. 결국 사람들은 사진보다 매일의 나를 믿어줬다.",
      next: "a2_eve"
    },
    a2_mis_friend: {
      bg: "classroom", sprite: "noeul", who: "노을",
      text: "노을이 교통정리에 나섰다. “쟤 그런 애 아니야. 내가 보증해.” 발 넓은 친구 하나가 변호사 열 명 몫을 했다. “친구 좋다는 게 이런 거지.” 으스대는 게 밉지 않았다.",
      effects: { friend: 1 },
      next: "a2_eve"
    },

    /* -- 봄학기 마무리: 옥상 -- */
    a2_eve: {
      bg: "sunset", sprite: "noeul", who: "노을",
      text: "봄이 끝나간다. 노을과 옥상에 앉았다. 노을이 다리를 흔들며 물었다. “야. 요즘 누구 생각할 때 네가 제일 많이 웃어?” …정곡이었다.",
      choices: [
        { label: "“지우 생각하면… 자꾸 무대가 떠올라.”", effects: { jiwoo: 2 }, next: "a3_00" },
        { label: "“다인 생각하면… 그 진짜 얼굴이 궁금해.”", effects: { dain: 2 }, next: "a3_00" },
        { label: "“사실 너희 전부. 이 봄 전부가 좋아.”", effects: { friend: 2, sincerity: 1 }, next: "a3_00" },
        { label: "“요즘은… 나 자신이 제일 궁금해졌어.”", effects: { sincerity: 2 }, next: "a3_00" }
      ]
    },

    /* ===================== 3막 — 벚꽃 엔딩 (수렴→분기) ===================== */

    a3_00: {
      bg: "sunset", sprite: null, who: null,
      text: "봄학기 종업식. 운동장 벚나무는 마지막 꽃잎을 털어내고 있었다. 한 계절이 통째로 끝나기 전에, 나는 결심했다. 적어도 후회는 남기지 말자고.",
      next: "a3_climax"
    },
    a3_climax: {
      bg: "path", sprite: null, who: null,
      text: "벚꽃이 다 지기 전에, 나는—",
      choices: [
        { label: "지우에게 간다. 그 한 곡의 대답을 들으러.", effects: { jiwoo: 3 }, next: "ending_route" },
        { label: "다인에게 간다. 가면 너머의 너를 보러.", effects: { dain: 3 }, next: "ending_route" },
        { label: "노을과 약속한다. 내년 봄에도, 우리 셋.", effects: { friend: 3 }, next: "ending_route" },
        { label: "혼자 벚꽃길을 걷는다. 나를 먼저 만나러.", effects: { sincerity: 3 }, next: "ending_route" }
      ]
    },

    /* ending_route 는 game.js 의 pickEnding() 이 처리하는 분기 노드 */
    ending_route: { router: true },

    /* ----------------------------- 엔딩들 ----------------------------- */
    end_jiwoo: {
      bg: "sunset", sprite: "jiwoo", who: null,
      ending: {
        key: "jiwoo",
        title: "🎸 기타 소리가 들리는 봄",
        body: "텅 빈 음악실, 지우가 기타를 안고 있었다. “…늦었네.” “안 늦었어.” 첫 코드가 울렸다. 무뚝뚝한 애가 고른 멜로디는 의외로 다정했다. 서툰 진심은, 완벽한 연주보다 오래 남는다는 걸 그날 알았다. 우리의 봄은, 작은 음악실에서 다시 시작됐다."
      }
    },
    end_dain: {
      bg: "sunset", sprite: "dain", who: null,
      ending: {
        key: "dain",
        title: "🌟 가면을 벗은 너에게",
        body: "벚나무 아래, 다인이 학생회 완장을 주머니에 넣었다. “회장 말고. 그냥 서다인으로 있어도 되는 사람, 너 하나면 돼.” 처음으로 그녀가 연습하지 않은 미소를 지었다. 완벽하지 않아서 더 예뻤다. 가면을 벗은 봄은, 비로소 진짜였다."
      }
    },
    end_friend: {
      bg: "sunset", sprite: "noeul", who: null,
      ending: {
        key: "friend",
        title: "🌱 우리, 내년에도",
        body: "노을이 새끼손가락을 내밀었다. “내년 벚꽃, 또 같이 보기. 약속.” 사랑만 봄인 건 아니다. 같이 망한 부스에서 굴러본 사이, 비를 같이 맞아본 사이— 그런 우정도 충분히 찬란한 계절이 된다. 연애 엔딩이 아니어도, 이건 분명 해피엔딩이었다."
      }
    },
    end_growth: {
      bg: "sunset", sprite: null, who: null,
      ending: {
        key: "growth",
        title: "🌷 나를 만나는 봄",
        body: "혼자 걷는 벚꽃길은 외롭지 않았다. 누군가의 옆자리가 되기 전에, 나는 내 자리부터 알고 싶었다. 무엇을 좋아하고, 어디로 가고 싶은지. 봄은 누군가를 만나는 계절이기도 하지만— 가끔은, 나 자신을 처음 만나는 계절이기도 하다. 가장 어른스러운 첫사랑은, 어쩌면 나 자신이었다."
      }
    }
  },

  /* 엔딩 도감용 메타데이터 (4종) */
  endingList: [
    { key: "jiwoo",  title: "🎸 기타 소리가 들리는 봄", hint: "무대 뒤의 그 애에게 더 다가갔다면…" },
    { key: "dain",   title: "🌟 가면을 벗은 너에게",     hint: "완벽한 미소 너머를 봐주었다면…" },
    { key: "friend", title: "🌱 우리, 내년에도",         hint: "사랑보다 진한 우정도 있는 법." },
    { key: "growth", title: "🌷 나를 만나는 봄",         hint: "나 자신에게 집중한 가장 어른스러운 봄." }
  ]
};
