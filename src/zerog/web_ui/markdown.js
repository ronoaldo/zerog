/**
 * Minimal XSS-safe Markdown renderer (zero external dependencies).
 * Always HTML-escapes raw text before applying formatting transforms.
 */

export function escapeHtml(raw) {
  return String(raw ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function isSafeUrl(url) {
  const trimmed = String(url || "").trim();
  if (!trimmed) return false;
  if (trimmed.startsWith("/") && !trimmed.startsWith("//")) return true;
  if (trimmed.startsWith("#")) return true;
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function formatInline(escapedText) {
  const codes = [];
  let text = escapedText.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codes.push(`<code>${code}</code>`) - 1;
    return `\u0000CODE${idx}\u0000`;
  });

  // Links [label](url)
  text = text.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, rawUrl) => {
    const decodedUrl = rawUrl
      .replaceAll("&amp;", "&")
      .replaceAll("&lt;", "<")
      .replaceAll("&gt;", ">")
      .replaceAll("&quot;", '"')
      .replaceAll("&#39;", "'");
    if (!isSafeUrl(decodedUrl)) {
      return `${label} (${rawUrl})`;
    }
    return `<a href="${escapeHtml(decodedUrl)}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  text = text.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  text = text.replace(/__([^_]+)__/g, "<strong>$1</strong>");
  text = text.replace(/~~([^~]+)~~/g, "<del>$1</del>");
  text = text.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");
  text = text.replace(/(?<!_)_([^_\n]+)_(?!_)/g, "<em>$1</em>");

  return text.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codes[Number(idx)] || "");
}

function renderTable(lines) {
  const parseRow = (line) =>
    line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split("|")
      .map((cell) => formatInline(cell.trim()));

  const headerCells = parseRow(lines[0]);
  const bodyLines = lines.slice(2);
  const thead = `<thead><tr>${headerCells.map((c) => `<th>${c}</th>`).join("")}</tr></thead>`;
  const tbodyRows = bodyLines
    .map((line) => `<tr>${parseRow(line).map((c) => `<td>${c}</td>`).join("")}</tr>`)
    .join("");
  return `<table>${thead}<tbody>${tbodyRows}</tbody></table>`;
}

export function renderMarkdown(source) {
  const normalized = String(source ?? "").replaceAll("\r\n", "\n");
  if (!normalized.trim()) {
    return "";
  }

  const codeBlocks = [];
  const withPlaceholders = normalized.replace(
    /```([^\n`]*)\n([\s\S]*?)```/g,
    (_, lang, code) => {
      const cleanLang = escapeHtml(lang.trim() || "text");
      const escapedCode = escapeHtml(code.replace(/\n$/, ""));
      const html =
        `<div class="code-block">` +
        `<div class="code-block-header"><span>${cleanLang}</span>` +
        `<button type="button" class="btn btn-ghost btn-xs copy-code-btn">Copy</button></div>` +
        `<pre><code>${escapedCode}</code></pre></div>`;
      const idx = codeBlocks.push(html) - 1;
      return `\n\u0000BLOCK${idx}\u0000\n`;
    },
  );

  // Also handle an unclosed trailing code fence cleanly during streaming.
  const trailingFenceIdx = withPlaceholders.indexOf("```");
  let working = withPlaceholders;
  if (trailingFenceIdx !== -1) {
    const rest = withPlaceholders.slice(trailingFenceIdx + 3);
    const nl = rest.indexOf("\n");
    const lang = nl === -1 ? "text" : rest.slice(0, nl).trim() || "text";
    const body = nl === -1 ? rest : rest.slice(nl + 1);
    const html =
      `<div class="code-block">` +
      `<div class="code-block-header"><span>${escapeHtml(lang)}</span>` +
      `<button type="button" class="btn btn-ghost btn-xs copy-code-btn">Copy</button></div>` +
      `<pre><code>${escapeHtml(body)}</code></pre></div>`;
    const idx = codeBlocks.push(html) - 1;
    working = `${withPlaceholders.slice(0, trailingFenceIdx)}\n\u0000BLOCK${idx}\u0000\n`;
  }

  const lines = escapeHtml(working).split("\n");
  const out = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    const blockMatch = trimmed.match(/^\u0000BLOCK(\d+)\u0000$/);
    if (blockMatch) {
      out.push(codeBlocks[Number(blockMatch[1])] || "");
      i += 1;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      out.push(`<h${level}>${formatInline(headingMatch[2])}</h${level}>`);
      i += 1;
      continue;
    }

    if (/^[-*_]{3,}$/.test(trimmed)) {
      out.push("<hr />");
      i += 1;
      continue;
    }

    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      /^\|?[\s:|-]+\|[\s:|-]*$/.test(lines[i + 1].trim())
    ) {
      const tableLines = [lines[i], lines[i + 1]];
      i += 2;
      while (i < lines.length && lines[i].trim().includes("|")) {
        tableLines.push(lines[i]);
        i += 1;
      }
      out.push(renderTable(tableLines));
      continue;
    }

    if (trimmed.startsWith("&gt;")) {
      const quoteLines = [];
      while (i < lines.length && lines[i].trim().startsWith("&gt;")) {
        quoteLines.push(lines[i].trim().replace(/^&gt;\s?/, ""));
        i += 1;
      }
      out.push(`<blockquote>${formatInline(quoteLines.join("<br />"))}</blockquote>`);
      continue;
    }

    if (/^[-*+]\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^[-*+]\s+/, ""))}</li>`);
        i += 1;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(`<li>${formatInline(lines[i].trim().replace(/^\d+\.\s+/, ""))}</li>`);
        i += 1;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }

    const paraLines = [];
    while (i < lines.length) {
      const current = lines[i].trim();
      if (
        !current ||
        /^\u0000BLOCK\d+\u0000$/.test(current) ||
        /^#{1,4}\s+/.test(current) ||
        current.startsWith("&gt;") ||
        /^[-*+]\s+/.test(current) ||
        /^\d+\.\s+/.test(current)
      ) {
        break;
      }
      paraLines.push(formatInline(current));
      i += 1;
    }
    if (paraLines.length > 0) {
      out.push(`<p>${paraLines.join("<br />")}</p>`);
    }
  }

  return out.join("\n");
}
