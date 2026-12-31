import {messages, descriptions, sections} from "./english.mjs";

const japanese = /[ぁ-龥]/u;

function translate(text) {
    const key = text.trim();
    if (!japanese.test(key)) return text;
    if (!Object.hasOwn(messages, key)) throw Error("Missing English text: " + key);
    return text.replace(key, messages[key]);
}

export function englishCatalog(entries, types) {
    return JSON.stringify({
        entries: entries.map(entry => {
            const description = descriptions[entry.id.split(".").pop()];
            const group = sections[entry.group];
            if (!description || !group) throw Error("Missing API translation: " + entry.id);
            return {...entry, description, group};
        }),
        types
    }, null, 4);
}

// The demos use double-quoted display strings. Keep identifiers and model data intact.
export function englishScript(source) {
    return source.replace(/"(?:[^"\\\n]|\\.)*"/gu, value => {
        if (!japanese.test(value)) return value;
        return JSON.stringify(translate(JSON.parse(value)));
    });
}

export function page(source, english) {
    const other = english ? "ja.html" : "index.html";
    const lang = english ? "ja" : "en";
    const label = english ? "Switch to Japanese" : "英語に切り替える";
    const link = `<a class="language" hreflang="${lang}" href="${other}" aria-label="${label}">
        <span aria-hidden="true">EN</span><span aria-hidden="true">JP</span></a>`;
    if (english) {
        source = source.replace('lang="ja"', 'lang="en"')
            .replace('例　量子化、attention', 'e.g. quantization, attention')
            .replace('項目を選択', 'Select an entry')
            .replace('予測曲線と目標曲線。横軸は入力、縦軸は出力', 'Prediction and target curves, input on x and output on y')
            .replace(/>([^<>\n]*[ぁ-龥][^<>\n]*)</gu, (_, text) => ">" + translate(text) + "<")
            .replaceAll('="train.js"', '="train-en.js"')
            .replace('src="search.js"', 'src="search-en.js"')
            .replace('src="app.js"', 'src="app-en.js"')
            .replaceAll(" . ", ". ");
        if (japanese.test(source)) throw Error("Untranslated page: " + source.split("\n").find(line => japanese.test(line)));
    } else {
        source = source.replace(/href="([.\/a-z]*\/)(#|")/g, 'href="$1ja.html$2');
    }
    return source.includes("</nav>") ? source.replace("</nav>", link + "</nav>") :
        source.replace("<header>", "<header>" + link);
}
