import { clubBadgePathFor } from "./clubBadgePaths";

describe("Italian club badge aliases", () => {
  test.each(["Inter", "Inter Milan", "Inter Milano", "Internazionale", "Internazionale Milano", "FC Internazionale Milano"])("maps %s to Inter", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/italy/inter.png");
  });

  test.each(["Milan", "AC Milan", "AC Milano"])("maps %s to AC Milan", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/italy/milan.png");
  });
});

describe("Bayern Munich badge names", () => {
  test.each(["Bayern Munich", "FC Bayern Munich", "Bayern München", "FC Bayern München", "Bayern Munchen"])("maps %s to the Bayern badge", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/germany/bayern-munchen.png");
  });
});

describe("Copenhagen badge names", () => {
  test.each(["Copenhagen", "FC Copenhagen", "København", "FC København", "FC Kobenhavn"])("maps %s to the Copenhagen badge", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/denmark/copenhagen.png");
  });
});

describe("Nordsjælland badge names", () => {
  test.each(["Nordsjælland", "FC Nordsjælland", "Nordsjaelland", "FC Nordsjaelland"])("maps %s to the Nordsjælland badge", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/denmark/nordsjaelland.png");
  });
});

describe("Västerås SK badge names", () => {
  test.each(["Västerås SK", "Vasteras SK", "Västerås", "Vasteras", "Västerås Sportklubb", "Vasteras SK FK"]) ("maps %s to the Västerås badge", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/sweden/vasteras-sk.png");
  });
});

describe("Shenzhen Peng City badge names", () => {
  test.each(["Shenzhen Peng City", "Shenzhen Peng City FC", "Shezhen Peng City FC"]) ("maps %s to the renamed Shenzhen badge", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/china/shenzhen-peng-city-fc.png");
  });
  test.each(["Shenzhen Xinpengcheng", "Shenzhen Xinpengcheng FC"]) ("keeps %s pointed at the original Shenzhen badge", (name) => {
    expect(clubBadgePathFor(name)).toBe("logos/china/shenzhen-xinpengcheng.png");
  });
});
