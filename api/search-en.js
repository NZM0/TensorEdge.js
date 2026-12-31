const el = id => document.getElementById(id);
function add(parent, tag, text) {
    const node = document.createElement(tag);
    if (text) node.textContent = text;
    parent.append(node);
    return node;
}

async function load() {
    const {entries, types} = await (await fetch("entries-en.json")).json();
    const examples = {
        "tf.webgpu.quantize": 'const q = tf.webgpu.quantize(w, {format: "int4-signed", groupSize: 32});',
        "tf.webgpu.rmsNorm": 'const y = tf.webgpu.rmsNorm(x, {weight: scale, epsilon: 1e-6});',
        "tf.webgpu.attention": 'const y = tf.webgpu.attention(q, k, v, {causal: true});',
        "tf.webgpu.loraLinear": 'optimizer.minimize(() => {\n    const y = tf.webgpu.loraLinear(x, w, {a, b});\n    return y.sub(target).square().mean();\n}, false, [a, b]);',
        "tf.saveCheckpoint": 'const blob = await tf.saveCheckpoint({\n    modelId: "curve-v1", variables: [a, b], keys: ["a", "b"], optimizer\n});',
        "tf.restoreCheckpoint": 'const next = await tf.restoreCheckpoint(blob, {\n    modelId: "curve-v1", variables: [a, b], keys: ["a", "b"]\n});\noptimizer.dispose();\noptimizer = next.optimizer;',
        "tf.webgpu.createKVCache": 'const cache = tf.webgpu.createKVCache({capacity: 128, numHeads: 2, headDim: 64});\ntry {\n    cache.append(k, v);\n    return tf.webgpu.cachedAttention(q, cache);\n} finally {\n    cache.dispose();\n}',
        "tf.webgpu.setMemoryPolicy": 'tf.webgpu.setMemoryPolicy({maxPoolBytes: 8 * 1024 ** 2});',
        "tf.webgpu.setOptimizationPolicy": 'tf.webgpu.setOptimizationPolicy({prefill: "auto", quantizedMatMul: "auto"});',
        "tf.webgpu.memory": 'const {usedBytes, pooledBytes} = tf.webgpu.memory();',
        "tf.openWeights": 'const model = await tf.openWeights(archive);\ntry {\n    console.log(model.keys());\n} finally {\n    model.dispose();\n}'
    };
    const all = [...entries, ...Object.entries(types).map(([id, signature]) => ({id, signature, group: "Related types"}))];
    const items = all.map(({id, group, signature, description}) => {
        const container = add(el("list"), "article");
        container.id = id;
        add(container, "small", group);
        const title = add(container, "h2");
        add(title, "a", id).href = "#" + id;
        if (description) add(container, "p", description);
        const pre = add(container, "pre");
        for (const part of signature.split(/(\b[A-Za-z_]\w*\b)/)) {
            if (part !== id && Object.hasOwn(types, part)) add(pre, "a", part).href = "#" + part;
            else pre.append(part);
        }
        if (examples[id]) {
            add(container, "small", "Example");
            add(container, "pre", examples[id]);
        }
        return {container, id, group, search: container.textContent.toLowerCase()};
    });
    function filter() {
        const query = el("query").value.trim().toLowerCase();
        el("links").replaceChildren();
        el("select").replaceChildren(new Option("Jump to entry", ""));
        let last;
        let count = 0;
        for (const item of items) {
            item.container.hidden = !item.search.includes(query);
            if (item.container.hidden) continue;
            if (last !== item.group) add(el("links"), "strong", item.group);
            last = item.group;
            add(el("links"), "a", item.id.replace(/^tf\.(webgpu\.)?/, "")).href = "#" + item.id;
            el("select").add(new Option(item.id, item.id));
            count++;
        }
        el("count").textContent = !query ? entries.length + " API　 /　 " + Object.keys(types).length + " types" :
            count ? count + " matches" : "No matches. Try another search.";
    }
    function jump() {
        const target = el(location.hash.slice(1));
        if (!target) return;
        if (target.hidden) {
            el("query").value = "";
            filter();
        }
        target.scrollIntoView();
    }
    el("query").oninput = () => {
        if (location.hash) history.replaceState(null, "", location.pathname);
        filter();
        window.scrollTo(0, 0);
    };
    el("select").onchange = event => {
        if (event.target.value) location.hash = event.target.value;
        jump();
    };
    window.addEventListener("hashchange", jump);
    filter();
    jump();
}
load().catch(error => el("count").textContent = String(error));

const language = document.querySelector(".language");
language.addEventListener("click", () => {
    language.hash = location.hash;
});
