import React from "react";
import "./countryFlag.css";
import englandFlag from "./assets/england-flag.png";

const entries = {
  AD: ["andorra", "andorran"], AE: ["united arab emirates", "uae", "emirati"], AF: ["afghanistan", "afghan"],
  AL: ["albania", "albanian"], AM: ["armenia", "armenian"], AO: ["angola", "angolan"], AR: ["argentina", "argentine", "argentinian"],
  AT: ["austria", "austrian"], AU: ["australia", "australian"], AZ: ["azerbaijan", "azerbaijani"], BA: ["bosnia and herzegovina", "bosnian", "herzegovinian"],
  BD: ["bangladesh", "bangladeshi"], BE: ["belgium", "belgian"], BF: ["burkina faso", "burkinabe"], BG: ["bulgaria", "bulgarian"],
  BH: ["bahrain", "bahraini"], BI: ["burundi", "burundian"], BJ: ["benin", "beninese"], BO: ["bolivia", "bolivian"], BR: ["brazil", "brazilian"],
  BY: ["belarus", "belarusian"], CA: ["canada", "canadian"], CD: ["democratic republic of the congo", "dr congo", "congolese"],
  CF: ["central african republic"], CG: ["republic of the congo", "congo"], CH: ["switzerland", "swiss"], CI: ["ivory coast", "cote d ivoire", "ivorian"],
  CL: ["chile", "chilean"], CM: ["cameroon", "cameroonian"], CN: ["china", "chinese"], CO: ["colombia", "colombian"], CR: ["costa rica", "costa rican"],
  CU: ["cuba", "cuban"], CV: ["cape verde", "cabo verde", "cape verdean"], CY: ["cyprus", "cypriot"], CZ: ["czechia", "czech republic", "czech"],
  DE: ["germany", "german"], DK: ["denmark", "danish"], DM: ["dominica", "dominican"], DO: ["dominican republic"], DZ: ["algeria", "algerian"],
  EC: ["ecuador", "ecuadorian"], EE: ["estonia", "estonian"], EG: ["egypt", "egyptian"], ER: ["eritrea", "eritrean"], ES: ["spain", "spanish"],
  ET: ["ethiopia", "ethiopian"], FI: ["finland", "finnish"], FJ: ["fiji", "fijian"], FR: ["france", "french"], GA: ["gabon", "gabonese"],
  GB: ["united kingdom", "british", "great britain", "uk"], GD: ["grenada", "grenadian"], GE: ["georgia", "georgian"], GH: ["ghana", "ghanaian"],
  GM: ["gambia", "gambian"], GN: ["guinea", "guinean"], GQ: ["equatorial guinea"], GR: ["greece", "greek"], GT: ["guatemala", "guatemalan"],
  GW: ["guinea bissau"], GY: ["guyana", "guyanese"], HN: ["honduras", "honduran"], HR: ["croatia", "croatian"], HT: ["haiti", "haitian"],
  HU: ["hungary", "hungarian"], ID: ["indonesia", "indonesian"], IE: ["ireland", "irish", "republic of ireland"], IL: ["israel", "israeli"],
  IN: ["india", "indian"], IQ: ["iraq", "iraqi"], IR: ["iran", "iranian"], IS: ["iceland", "icelandic"], IT: ["italy", "italian"],
  JM: ["jamaica", "jamaican"], JO: ["jordan", "jordanian"], JP: ["japan", "japanese"], KE: ["kenya", "kenyan"], KG: ["kyrgyzstan", "kyrgyz"],
  KH: ["cambodia", "cambodian"], KR: ["south korea", "korea republic", "korean"], KW: ["kuwait", "kuwaiti"], KZ: ["kazakhstan", "kazakhstani"],
  LB: ["lebanon", "lebanese"], LR: ["liberia", "liberian"], LY: ["libya", "libyan"], MA: ["morocco", "moroccan"], MD: ["moldova", "moldovan"],
  ME: ["montenegro", "montenegrin"], MG: ["madagascar", "malagasy"], MK: ["north macedonia", "macedonia", "macedonian"], ML: ["mali", "malian"],
  MM: ["myanmar", "burma", "myanmarese"], MN: ["mongolia", "mongolian"], MR: ["mauritania", "mauritanian"], MT: ["malta", "maltese"],
  MX: ["mexico", "mexican"], MY: ["malaysia", "malaysian"], MZ: ["mozambique", "mozambican"], NA: ["namibia", "namibian"], NG: ["nigeria", "nigerian"],
  NI: ["nicaragua", "nicaraguan"], NL: ["netherlands", "dutch", "holland"], NO: ["norway", "norwegian"], NP: ["nepal", "nepalese"], NZ: ["new zealand", "new zealander"],
  OM: ["oman", "omani"], PA: ["panama", "panamanian"], PE: ["peru", "peruvian"], PG: ["papua new guinea"], PH: ["philippines", "filipino"],
  PK: ["pakistan", "pakistani"], PL: ["poland", "polish"], PS: ["palestine", "palestinian"], PT: ["portugal", "portuguese"], PY: ["paraguay", "paraguayan"],
  QA: ["qatar", "qatari"], RO: ["romania", "romanian"], RS: ["serbia", "serbian"], RU: ["russia", "russian"], RW: ["rwanda", "rwandan"],
  SA: ["saudi arabia", "saudi", "saudi arabian"], SC: ["seychelles", "seychellois"], SD: ["sudan", "sudanese"], SE: ["sweden", "swedish"],
  SG: ["singapore", "singaporean"], SI: ["slovenia", "slovenian"], SK: ["slovakia", "slovak"], SL: ["sierra leone", "sierra leonean"],
  SN: ["senegal", "senegalese"], SO: ["somalia", "somali"], SR: ["suriname", "surinamese"], SV: ["el salvador", "salvadoran"], SY: ["syria", "syrian"],
  TD: ["chad", "chadian"], TG: ["togo", "togolese"], TH: ["thailand", "thai"], TJ: ["tajikistan", "tajik"], TN: ["tunisia", "tunisian"],
  TR: ["turkey", "türkiye", "turkish"], TT: ["trinidad and tobago", "trinidadian", "tobagonian"], TZ: ["tanzania", "tanzanian"],
  UA: ["ukraine", "ukrainian"], UG: ["uganda", "ugandan"], US: ["united states", "united states of america", "usa", "us", "american"],
  UY: ["uruguay", "uruguayan"], UZ: ["uzbekistan", "uzbek"], VE: ["venezuela", "venezuelan"], VN: ["vietnam", "vietnamese"],
  XK: ["kosovo", "kosovan"], YE: ["yemen", "yemeni"], ZA: ["south africa", "south african"], ZM: ["zambia", "zambian"], ZW: ["zimbabwe", "zimbabwean"],
  GB_ENG: ["england", "english"], GB_SCT: ["scotland", "scottish"], GB_WLS: ["wales", "welsh"], GB_NIR: ["northern ireland", "northern irish"],
};
const normalise = (value) => String(value || "").toLocaleLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]+/g, " ").trim();
const lookup = new Map(Object.entries(entries).flatMap(([code, names]) => names.map((name) => [normalise(name), code])));
const codeFor = (country) => {
  const value = String(country || "").trim();
  return /^[A-Za-z]{2}$/.test(value) ? value.toUpperCase() : lookup.get(normalise(value)) || "";
};
const flagFor = (code) => {
  if (!code) return "";
  if (code.startsWith("GB_")) {
    const subdivision = code === "GB_ENG" ? "eng" : code === "GB_SCT" ? "sct" : code === "GB_WLS" ? "wls" : "";
    return subdivision ? String.fromCodePoint(0x1f3f4, ...Array.from(subdivision, (letter) => 0xe0000 + letter.charCodeAt(0)), 0xe007f) : "🇬🇧";
  }
  return String.fromCodePoint(...code.split("").map((letter) => 127397 + letter.charCodeAt(0)));
};

export function CountryFlag({ country, size = 18 }) {
  const code = codeFor(country);
  if (!code) return null;
  if (code === "GB_ENG") return <img className="sr-country-flag sr-country-flag-image" src={englandFlag} alt={`${country} flag`} title={country} style={{ width: `${size * 1.35}px`, height: `${size * 1.35}px` }} />;
  const flag = flagFor(code);
  return flag ? <span className="sr-country-flag" role="img" aria-label={`${country} flag`} title={country} style={{ fontSize: size, lineHeight: 1 }}>{flag}</span> : null;
}

export function FlaggedNationality({ country, size = 18 }) {
  if (!country) return <>—</>;
  const countries = String(country).split(/\s*(?:\/|;|\|)\s*/).filter(Boolean);
  return <span className="sr-nationality-with-flag">{countries.map((name, index) => <React.Fragment key={`${name}-${index}`}><span className="sr-nationality-item"><CountryFlag country={name} size={size}/><span>{name}</span></span>{index < countries.length - 1 && <span aria-hidden="true"> · </span>}</React.Fragment>)}</span>;
}
