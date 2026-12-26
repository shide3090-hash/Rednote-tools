"""RedNote Video Transcript - flat single-file app for blitz.cloud free (templates/CSS/JS embedded).

Paste a RedNote/Xiaohongshu link (or whole share text) OR upload a video file
(up to 20 MB) -> transcript with timestamps, copy, .txt/.srt download, and an
optional English translation (Whisper translate task). No signup/login.

Design limits (intentional, for ~0.5 vCPU / 1 GB RAM):
- ONE transcription at a time; extra jobs wait in an in-memory queue.
- faster-whisper "tiny" model by default, int8 quantization.
- Jobs/results live in memory only and expire after JOB_TTL_SECONDS.
"""
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import defaultdict, deque
from queue import Queue
from urllib.parse import urlparse

from flask import Flask, Response, jsonify, render_template, request, abort

# ---------------------------------------------------------------- config
PORT = int(os.environ.get("PORT", "8080"))
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "tiny")          # tiny|base|small
WHISPER_THREADS = int(os.environ.get("WHISPER_THREADS", "2"))
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "20"))
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_SECONDS", "3600"))
RATE_LIMIT_PER_HOUR = int(os.environ.get("RATE_LIMIT_PER_HOUR", "10"))
MAX_DOWNLOAD_MB = int(os.environ.get("MAX_DOWNLOAD_MB", "50"))
MAX_DURATION_SEC = int(os.environ.get("MAX_DURATION_SEC", "600"))
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "")
SITE_NAME = "RedNote Video Transcript"

ALLOWED_HOSTS = {
    "xhslink.com", "www.xhslink.com",
    "xiaohongshu.com", "www.xiaohongshu.com",
    "rednote.com", "www.rednote.com", "r.rednote.com",
    "xhslink.cn", "www.xhslink.cn",
}
ALLOWED_HOST_SUFFIXES = (".rednote.com", ".xiaohongshu.com",
                         ".xhslink.com", ".xhslink.cn")
ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v",
               ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}
URL_RE = re.compile(r"https?://[^\s\"'<>，。、）)]+", re.IGNORECASE)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# ---- embedded templates/CSS/JS (flat package: no templates/ or static/ folders) ----
from jinja2 import DictLoader as _DictLoader
_TEMPLATES = {
    'about.html': '{% extends "base.html" %}\n{% block title %}About RedNote Video Transcript{% endblock %}\n{% block content %}\n<h1>About this tool</h1>\n<p>RedNote Video Transcript is a small free utility that turns the speech in a\nRedNote (Xiaohongshu) video into readable text. It was built for people who\nwant to understand, search, quote, or translate a video\'s spoken content\nwithout watching it repeatedly or typing it out by hand.</p>\n<p>You can paste a share link copied from the RedNote app, or upload a video\nfile you already have. The result includes timestamps, a copy button, plain\ntext and subtitle (.srt) downloads, and an optional English translation.\nThere are no accounts and no signup.</p>\n<p>This site is independent and is not affiliated with, endorsed by, or\nconnected to RedNote or Xiaohongshu. Please only transcribe content you have\nthe right to use, and respect creators\' copyright when sharing transcripts.</p>\n{% endblock %}\n',
    'base.html': '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>{% block title %}RedNote Video Transcript - Free Xiaohongshu Video to Text{% endblock %}</title>\n<meta name="description" content="{% block desc %}Paste a RedNote (Xiaohongshu) video link or upload a video file and get a free transcript with timestamps. No signup. Copy, download .txt/.srt, English translation.{% endblock %}">\n<meta name="robots" content="index,follow">\n<link rel="canonical" href="{{ request.base_url }}">\n<meta property="og:title" content="RedNote Video Transcript">\n<meta property="og:description" content="Free RedNote / Xiaohongshu video to text. Paste a link or upload a video - no signup.">\n<meta property="og:type" content="website">\n<style>\n\n*{box-sizing:border-box}\nbody{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;color:#1c1c22;background:#fafafa;line-height:1.55}\nheader{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between;padding:14px 20px;background:#fff;border-bottom:1px solid #e5e5ea}\n.logo{font-weight:800;color:#1c1c22;text-decoration:none;font-size:1.15rem}\nnav a{margin-left:14px;color:#333;text-decoration:none}\nnav a.on{font-weight:700;color:#1c1c22}\nmain{max-width:820px;margin:0 auto;padding:20px}\n.lead{font-size:1.08rem;color:#444}\n.card{background:#fff;border:1px solid #e5e5ea;border-radius:12px;padding:18px;margin:18px 0}\ntextarea,input[type=file]{width:100%;padding:10px;border:1px solid #ccc;border-radius:8px;font:inherit;margin:6px 0 12px}\nbutton,.btn{background:#137333;color:#fff;border:0;border-radius:8px;padding:11px 20px;font:inherit;font-weight:700;cursor:pointer;text-decoration:none;display:inline-block}\nbutton:disabled{opacity:.55;cursor:wait}\n.check{display:block;margin:8px 0 14px}\n.status{margin-top:12px;font-weight:600}\n.status.err{color:#b00020}\n.muted{color:#666}\n#segments p{margin:6px 0}\n.ts{color:#1c1c22;font-weight:700;font-variant-numeric:tabular-nums;margin-right:8px}\n.row{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px}\n.ad-slot{border:1px dashed #bbb;color:#999;text-align:center;padding:28px 10px;margin:26px 0;border-radius:8px;background:#fff}\nfooter{max-width:820px;margin:0 auto;padding:20px;color:#666;font-size:.92rem}\nfooter a{color:#444}\n\n.tabs{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0 4px}\n.tab{background:#fff;color:#333;border:1px solid #ddd}\n.tab.on{background:#137333;color:#fff;border-color:#137333}\nselect,input[type=number]{padding:9px;border:1px solid #ccc;border-radius:8px;font:inherit;margin:6px 8px 12px 4px}\nlabel{display:block;margin:6px 0}\n.boxrow{display:flex;flex-wrap:wrap;gap:6px}\n.boxrow input{width:80px}\n\n.badges{margin:6px 0 14px;font-size:1.25rem;font-weight:800;color:#1c1c22;line-height:1.5}\n.badge{display:block}\n\n\n\n.cards{display:grid;grid-template-columns:1fr;gap:14px;margin:18px 0}\n.tool-card{display:block;background:#137333;border:0;border-radius:14px;padding:22px 20px;text-decoration:none;color:#fff;text-align:center}\n.tool-card strong{display:block;font-size:1.35rem;margin-bottom:8px;color:#fff}\n.tool-card span{display:block;color:#fff}\n.tool-card .open{margin-top:12px;font-weight:800;color:#fff;text-decoration:underline}\n.big-input{font-size:1.1rem;padding:16px}\n.big-btn{width:100%;font-size:1.3rem;padding:18px;border-radius:12px;margin-top:6px}\n.upload-label{font-weight:700;margin-top:10px}\n.advanced{margin-top:16px;color:#444}\n.advanced summary{cursor:pointer;font-weight:700;padding:8px 0}\n.big-row .btn,.big-row button{font-size:1.1rem;padding:14px 22px}\n.tool-links li{margin:6px 0}\nh1{margin:8px 0}\n\n.contains{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}\n.chip{background:#fff;border:2px solid #ddd;border-radius:999px;padding:7px 14px;font-weight:700}\n.chip-on{border-color:#137333;color:#1c1c22;background:#e8f5ec}\n.highlight-note{background:#fff8e1;border:1px solid #f0d48a;border-radius:10px;padding:10px 14px}\n\n</style>\n</head>\n<body>\n<header>\n  <a class="logo" href="/">RedNote Video Transcript</a>\n  <nav>\n    <a href="/" {% if page==\'home\' %}class="on"{% endif %}>Tool</a>\n    <a href="/guide" {% if page==\'guide\' %}class="on"{% endif %}>Guide</a>\n    <a href="/faq" {% if page==\'faq\' %}class="on"{% endif %}>FAQ</a>\n    <a href="/about" {% if page==\'about\' %}class="on"{% endif %}>About</a>\n    <a href="/contact" {% if page==\'contact\' %}class="on"{% endif %}>Contact</a>\n  </nav>\n</header>\n<main>\n{% block content %}{% endblock %}\n<!-- Ad slot placeholder: paste your AdSense ad unit code here AFTER approval.\n     Do not put fake/test ad code here. -->\n<div class="ad-slot" aria-hidden="true">Advertisement</div>\n</main>\n<footer>\n  <a href="/privacy">Privacy Policy</a> &middot; <a href="/terms">Terms of Use</a>\n  &middot; <a href="/contact">Contact</a>\n  <p>Not affiliated with RedNote or Xiaohongshu. Transcripts are generated\n  automatically and may contain errors.</p>\n</footer>\n{% block scripts %}{% endblock %}\n</body>\n</html>\n',
    'contact.html': '{% extends "base.html" %}\n{% block title %}Contact{% endblock %}\n{% block content %}\n<h1>Contact</h1>\n<p>Found a bug, or a link that should work but does not? Send us the details\n(the link you tried and the exact error message help most).</p>\n{% if contact_email %}\n<p>Email: <a href="mailto:{{ contact_email }}">{{ contact_email }}</a></p>\n<form id="contact-form">\n<label>Your message<br><textarea id="cmsg" rows="5" required></textarea></label>\n<button type="submit">Send via your email app</button>\n</form>\n<script>\ndocument.getElementById(\'contact-form\').addEventListener(\'submit\', function(e){\n  e.preventDefault();\n  var body = encodeURIComponent(document.getElementById(\'cmsg\').value);\n  window.location.href = \'mailto:{{ contact_email }}?subject=RedNote%20Video%20Transcript&body=\' + body;\n});\n</script>\n{% else %}\n<p>The contact email has not been configured yet by the site owner.\n(Set the CONTACT_EMAIL environment variable - see README.)</p>\n{% endif %}\n{% endblock %}\n',
    'faq.html': '{% extends "base.html" %}\n{% block title %}RedNote Transcript FAQ{% endblock %}\n{% block content %}\n<h1>Frequently asked questions</h1>\n<h2>Is it free? Do I need an account?</h2>\n<p>Yes, it is free, and there is no signup or login anywhere on this site.</p>\n<h2>Which links work?</h2>\n<p>Fresh RedNote/Xiaohongshu share links (xhslink.com or xiaohongshu.com) copied\nfrom the app\'s Share menu work best. Expired links, deleted videos, photo-only\nnotes, and login-gated content cannot be downloaded - the tool will tell you\nplainly instead of guessing.</p>\n<h2>Can I upload a video instead?</h2>\n<p>Yes. Upload a video or audio file up to 20 MB and it will be transcribed the\nsame way.</p>\n<h2>How long does it take?</h2>\n<p>Usually under a couple of minutes for a short video. Only one transcript is\nprocessed at a time, so at busy moments you may wait in a queue; your position\nis shown on the page.</p>\n<h2>Which languages are supported?</h2>\n<p>Speech recognition supports many languages, including Chinese and English,\nand detects the language automatically. An English translation can be requested\nwith the checkbox.</p>\n<h2>Are my transcripts stored or published?</h2>\n<p>No. Results are kept in server memory only for a short time so you can copy\nor download them, then they are discarded. Uploaded files are deleted after\nprocessing. We never publish your transcripts as site content.</p>\n<h2>Why did my transcript have mistakes?</h2>\n<p>Transcription is automatic. Background music, fast speech, accents, and\nslang reduce accuracy. Please verify important details against the video.</p>\n{% endblock %}\n',
    'guide.html': '{% extends "base.html" %}\n{% block title %}How to Get a RedNote Video Transcript - Guide{% endblock %}\n{% block content %}\n<h1>Guide: how to transcribe a RedNote video</h1>\n<h2>Method 1 - paste the share link (recommended)</h2>\n<ol>\n<li>Open the video in the RedNote (Xiaohongshu) app.</li>\n<li>Tap the <strong>Share</strong> button, then <strong>Copy Link</strong>.</li>\n<li>Come back here and paste. The copied text contains extra words around the\nlink - that is fine, paste everything and we extract the link automatically.</li>\n<li>Press <strong>Get Transcript</strong> and wait for the result.</li>\n</ol>\n<h2>Why fresh links matter</h2>\n<p>RedNote share links contain a temporary token. Old links copied days ago,\nlinks from screenshots, or links that have been forwarded many times often stop\nworking and RedNote asks for login instead of giving the video. If you see an\nerror saying the link may be expired or login-gated, simply copy a\n<strong>fresh</strong> Share link from the app and try again. Photo-only notes\nhave no video and cannot be transcribed.</p>\n<h2>Method 2 - upload the video file</h2>\n<p>If you already saved the video on your phone or computer, use the upload\noption instead. Files up to 20 MB are accepted. This also works when a link\nrefuses to download. Your file is processed and then deleted from the server;\nit is never published.</p>\n<h2>Reading the result</h2>\n<p>Each line shows the time the words were spoken. Use <strong>Copy text</strong>\nto paste the transcript anywhere, <strong>.txt</strong> for a plain text file,\nor <strong>.srt</strong> if you want subtitles for a video editor. The optional\nEnglish translation is generated automatically, so treat it as a helpful\nsummary of meaning rather than a perfect translation.</p>\n<h2>Tips for better accuracy</h2>\n<ul>\n<li>Clear speech with little background music transcribes best.</li>\n<li>Very fast speech, slang, and mixed languages can cause mistakes.</li>\n<li>Always re-check names, numbers, and prices against the original video.</li>\n</ul>\n<h2>Other tools on this site</h2>\n<ul>\n<li><strong>Captions/Subtitles:</strong> generate .srt/.vtt subtitle files,\noptionally burned onto the video.</li>\n<li><strong>Download Video:</strong> save the original source MP4 from a fresh\nshare link (normally no added watermark). Expired/login-gated links cannot be\ndownloaded.</li>\n<li><strong>Add Captions:</strong> burn auto-generated or your own SRT\ncaptions onto an uploaded video.</li>\n<li><strong>Remove Captions:</strong> blur, cover, or crop out a caption area.\nThis is not invisible removal - a patch remains, depending on the background.</li>\n</ul>\n{% endblock %}\n',
    'index.html': '{% extends "base.html" %}\n{% block title %}RedNote Tools - 100% Free, No Login: Transcript, Video/Picture Download, Captions{% endblock %}\n{% block desc %}Free RedNote (Xiaohongshu) tools, no login or sign-up: video transcript, downloader without watermark (video, pictures, live pictures), add captions, remove captions.{% endblock %}\n{% block content %}\n<div class="badges" aria-label="Free, no login needed">\n  <span class="badge">100% Free</span>\n  <span class="badge">No Login / No Sign-Up Needed</span>\n  <span class="badge">Free of Cost</span>\n</div>\n<h1>Free RedNote Tools</h1>\n<p class="lead">Pick a tool. Paste a link or upload a video. Done.\nNo account, no payment, nothing to install.</p>\n<div class="cards">\n{% for tool in tools %}\n  <a class="tool-card" href="/{{ tool.slug }}">\n    <strong>{{ tool.name }}</strong>\n    <span>{{ tool.desc }}</span>\n    <span class="open">Open tool &rarr;</span>\n  </a>\n{% endfor %}\n</div>\n<p class="muted">One job runs at a time on our free server; if others are\nahead of you, your tool page shows your queue position. See the\n<a href="/guide">guide</a> and <a href="/faq">FAQ</a> for tips. Only\ntranscribe/download content you have the right to use.</p>\n{% endblock %}\n',
    'privacy.html': '{% extends "base.html" %}\n{% block title %}Privacy Policy{% endblock %}\n{% block content %}\n<h1>Privacy Policy</h1>\n<p><em>Last updated: December 2026. This is a plain-language policy for this\nsmall tool; the site owner should review it before monetizing.</em></p>\n<h2>What we process</h2>\n<ul>\n<li><strong>Links you paste</strong> are used only to download that video\'s\naudio for transcription.</li>\n<li><strong>Files you upload</strong> are processed to extract audio and are\ndeleted from the server after transcription finishes or fails.</li>\n<li><strong>Transcripts</strong> are held in server memory for a short time\n(about one hour) so you can copy/download them, then discarded. They are not\npublished and not sold.</li>\n</ul>\n<h2>Accounts and tracking</h2>\n<p>There are no user accounts. We do not ask for your name, email, or password\nto use the tool. Basic server logs (IP address, time, page) may be kept by the\nhosting provider for security and abuse prevention, and a simple per-IP rate\nlimit is applied.</p>\n<h2>Advertising and cookies</h2>\n<p>If advertising (such as Google AdSense) is enabled on this site, the ad\nprovider may use cookies to serve and measure ads. You can control cookies in\nyour browser settings. Ad slots on this site are placeholders until the owner\nadds an approved ad code.</p>\n<h2>Third parties</h2>\n<p>Video downloads are fetched from RedNote/Xiaohongshu servers. Speech\nrecognition runs on our own server; your audio is not sent to a third-party\ntranscription service.</p>\n<h2>Contact</h2>\n<p>Questions about privacy: see the <a href="/contact">Contact</a> page.</p>\n{% endblock %}\n',
    'terms.html': '{% extends "base.html" %}\n{% block title %}Terms of Use{% endblock %}\n{% block content %}\n<h1>Terms of Use</h1>\n<p><em>Last updated: December 2026.</em></p>\n<ul>\n<li>This tool is provided free, "as is", without warranties. Transcripts are\ngenerated automatically and may contain errors; verify important information\nagainst the original video.</li>\n<li>Only transcribe content you own or have permission to use. You are\nresponsible for respecting creators\' copyright and RedNote/Xiaohongshu\'s terms\nwhen downloading or sharing content.</li>\n<li>Do not abuse the service: no automated bulk requests, no attempts to\noverload the server, and no illegal content. Rate limits apply and abusive\naccess may be blocked.</li>\n<li>Availability is not guaranteed. Links that are expired, deleted, or\nlogin-gated cannot be processed, and the service may be slow or unavailable at\nbusy times.</li>\n<li>This site is not affiliated with RedNote or Xiaohongshu.</li>\n</ul>\n<p>By using this site you agree to these terms.</p>\n{% endblock %}\n',
    'tool.html': '{% extends "base.html" %}\n{% block title %}{{ cfg.title }}{% endblock %}\n{% block desc %}{{ cfg.desc }}{% endblock %}\n{% block content %}\n<div class="badges" aria-label="Free, no login needed">\n  <span class="badge">100% Free</span>\n  <span class="badge">No Login / No Sign-Up Needed</span>\n  <span class="badge">Free of Cost</span>\n</div>\n<h1>{{ cfg.h1 }}</h1>\n<p class="lead">{{ cfg.intro }}</p>\n{% if cfg.contains %}\n<div class="contains">\n  {% for item in cfg.contains %}\n  <span class="chip{% if highlight and item.startswith(highlight) %} chip-on{% endif %}">{{ item }}</span>\n  {% endfor %}\n</div>\n{% if highlight %}<p class="highlight-note">You came for <strong>{{ highlight }}</strong> - paste the link below and press Download; {{ highlight }} will appear in the results if the note contains them.</p>{% endif %}\n{% endif %}\n\n<section class="card panel" id="panel-{{ cfg.tool }}">\n  {% if cfg.input in ("link", "link_or_upload") %}\n  <textarea class="link big-input" rows="2" placeholder="{{ cfg.placeholder }}"></textarea>\n  {% endif %}\n  {% if cfg.input in ("upload", "link_or_upload") %}\n  <label class="upload-label">{% if cfg.input == "link_or_upload" %}...or upload a video file (max {{ max_mb }} MB){% else %}Upload your video file (max {{ max_mb }} MB){% endif %}\n    <input type="file" class="file big-input" accept="video/*,audio/*,.mkv">\n  </label>\n  {% endif %}\n  <button class="go big-btn" data-tool="{{ cfg.tool }}">{{ cfg.button }}</button>\n\n  <details class="advanced">\n    <summary>Advanced options (optional)</summary>\n    {% if cfg.tool == "transcript" %}\n    <label class="check"><input type="checkbox" class="translate" checked>\n    Also translate to English (takes a little longer)</label>\n    {% elif cfg.tool == "captions" %}\n    <label class="check"><input type="checkbox" class="burn" checked>\n    Burn captions onto the video (MP4 download). Untick for subtitle files only.</label>\n    <p>Add your own captions instead: upload a video and paste edited SRT\n    captions here - they will be burned onto the video.</p>\n    <textarea class="srt" rows="4" placeholder="Optional: paste SRT captions here"></textarea>\n    {% elif cfg.tool == "caption_remove" %}\n    <label>Caption position\n      <select class="position">\n        <option value="bottom" selected>Bottom</option>\n        <option value="middle">Middle</option>\n        <option value="top">Top</option>\n        <option value="custom">Custom box (%)</option>\n      </select></label>\n    <div class="boxrow" hidden>\n      <label>X % <input type="number" class="box_x" min="0" max="100" value="5"></label>\n      <label>Y % <input type="number" class="box_y" min="0" max="100" value="80"></label>\n      <label>Width % <input type="number" class="box_w" min="2" max="100" value="90"></label>\n      <label>Height % <input type="number" class="box_h" min="2" max="100" value="17"></label>\n    </div>\n    <label>Method\n      <select class="method">\n        <option value="blur" selected>Blur the caption area</option>\n        <option value="cover">Cover with black bar</option>\n        <option value="crop">Crop the band out (top/bottom only)</option>\n      </select></label>\n    {% else %}\n    <p>No options needed - just paste a fresh share link. Expired or\n    login-gated links cannot be processed; copy a fresh Share &rarr; Copy\n    Link from the RedNote app.</p>\n    {% endif %}\n  </details>\n</section>\n\n<p id="status" class="status" role="status"></p>\n\n<section class="card" id="result-card" hidden>\n  <h2>Your result</h2>\n  <p id="meta" class="muted"></p>\n  <div id="segments"></div>\n  <div id="fulltext-wrap" hidden>\n    <h3>Full text</h3>\n    <textarea id="fulltext" rows="6" readonly></textarea>\n  </div>\n  <div id="translation-wrap" hidden>\n    <h3>English translation</h3>\n    <textarea id="translation" rows="6" readonly></textarea>\n  </div>\n  <div class="row big-row" id="downloads"></div>\n</section>\n\n<section>\n  <h2>How it works</h2>\n  <ol>\n    <li>{% if cfg.input == "upload" %}Upload your video file.{% else %}Copy a fresh share link in the RedNote app (Share &rarr; Copy Link) and paste it above.{% endif %}</li>\n    <li>Press the big <strong>{{ cfg.button }}</strong> button and wait a moment.</li>\n    <li>Copy or download your result. Files are deleted from our server after about an hour.</li>\n  </ol>\n</section>\n\n<section>\n  <h2>More free tools</h2>\n  <ul class="tool-links">\n  {% for tool in others %}\n    <li><a href="/{{ tool.slug }}">{{ tool.name }}</a></li>\n  {% endfor %}\n  </ul>\n</section>\n{% endblock %}\n{% block scripts %}<script>\n\nconst $=id=>document.getElementById(id);\nlet pollTimer=null,currentBtn=null;\ndocument.querySelectorAll(\'.tab\').forEach(t=>t.addEventListener(\'click\',()=>{\n  document.querySelectorAll(\'.tab\').forEach(x=>x.classList.toggle(\'on\',x===t));\n  document.querySelectorAll(\'.panel\').forEach(p=>p.hidden=p.id!==\'panel-\'+t.dataset.tab);\n}));\ndocument.querySelectorAll(\'.position\').forEach(sel=>sel.addEventListener(\'change\',()=>{\n  const row=sel.closest(\'.panel\').querySelector(\'.boxrow\');\n  if(row)row.hidden=sel.value!==\'custom\';\n}));\nfunction setStatus(msg,isErr){const s=$(\'status\');s.textContent=msg;s.className=\'status\'+(isErr?\' err\':\'\');}\nfunction ts(sec){const m=Math.floor(sec/60),s=Math.floor(sec%60);return String(m).padStart(2,\'0\')+\':\'+String(s).padStart(2,\'0\');}\nasync function poll(id){\n  try{\n    const r=await fetch(\'/api/jobs/\'+id);const d=await r.json();\n    if(d.status===\'queued\')setStatus(\'Waiting in queue - position \'+d.position+\'. Please keep this page open...\');\n    else if(d.status===\'working\')setStatus(d.stage||\'Working...\');\n    else if(d.status===\'error\'){clearInterval(pollTimer);setStatus(d.error||\'Something went wrong.\',true);if(currentBtn)currentBtn.disabled=false;}\n    else if(d.status===\'done\'){clearInterval(pollTimer);showResult(id,d);setStatus(\'Done!\');if(currentBtn)currentBtn.disabled=false;}\n  }catch(e){}\n}\nfunction dl(href,label){return \'<a class="btn" href="\'+href+\'">\'+label+\'</a>\';}\nfunction showResult(id,d){\n  const res=d.result||{};\n  $(\'result-card\').hidden=false;\n  $(\'meta\').textContent=res.note||((res.language?\'Language: \'+res.language:\'\')+(res.duration?\' - duration \'+res.duration+\'s\':\'\'));\n  let links=\'\';\n  if(res.segments){\n    $(\'segments\').innerHTML=res.segments.map(s=>\'<p><span class="ts">\'+ts(s.start)+\'</span>\'+s.text.replace(/</g,\'&lt;\')+\'</p>\').join(\'\');\n    $(\'fulltext-wrap\').hidden=false;$(\'fulltext\').value=res.text||\'\';\n    links+=\'<button id="copy">Copy text</button>\';\n    links+=dl(\'/api/jobs/\'+id+\'/download?format=txt\',\'Download .txt\');\n    links+=dl(\'/api/jobs/\'+id+\'/download?format=srt\',\'Download .srt\');\n    links+=dl(\'/api/jobs/\'+id+\'/download?format=vtt\',\'Download .vtt\');\n  }else{$(\'segments\').innerHTML=\'\';$(\'fulltext-wrap\').hidden=true;}\n  if(res.translation){$(\'translation-wrap\').hidden=false;$(\'translation\').value=res.translation;}\n  else $(\'translation-wrap\').hidden=true;\n  const labels={video:\'Download Original - No Watermark (MP4)\',q1440:\'Download 1440p (MP4)\',q1080:\'Download 1080p (MP4)\',q720:\'Download 720p (MP4)\',q540:\'Download 540p (MP4)\',pictures:\'Download Pictures (ZIP)\',live:\'Download Live Pictures (ZIP)\',mp4:\'Download MP4\'};\n  if(d.outputs&&d.outputs.length){\n    d.outputs.forEach(o=>{links+=dl(\'/api/jobs/\'+id+\'/output/\'+o.key,labels[o.key]||(\'Download \'+o.name));});\n  }else if(d.has_output){links+=dl(\'/api/jobs/\'+id+\'/output\',\'Download file\');}\n  const quals=(res.summary&&res.summary.qualities)||[];\n  quals.forEach(q=>{links+=\'<button class="qbtn" data-q="\'+q+\'" data-src="\'+id+\'">Download \'+q+\'p (MP4)</button>\';});\n  $(\'downloads\').innerHTML=links;\n  document.querySelectorAll(\'.qbtn\').forEach(b=>b.addEventListener(\'click\',()=>makeQuality(b)));\n  const copy=$(\'copy\');\n  if(copy)copy.addEventListener(\'click\',async()=>{\n    try{await navigator.clipboard.writeText($(\'fulltext\').value);}catch(e){$(\'fulltext\').select();document.execCommand(\'copy\');}\n    copy.textContent=\'Copied!\';setTimeout(()=>copy.textContent=\'Copy text\',2000);\n  });\n  $(\'result-card\').scrollIntoView({behavior:\'smooth\'});\n}\nasync function makeQuality(btn){\n  const q=btn.dataset.q;btn.disabled=true;btn.textContent=\'Making \'+q+\'p copy, please wait...\';\n  try{\n    const fd=new FormData();fd.append(\'tool\',\'quality\');fd.append(\'target\',q);fd.append(\'job_id\',btn.dataset.src);\n    const r=await fetch(\'/api/jobs\',{method:\'POST\',body:fd});const d=await r.json();\n    if(!r.ok){btn.disabled=false;btn.textContent=\'Download \'+q+\'p (MP4)\';setStatus(d.error||\'Request failed.\',true);return;}\n    const timer=setInterval(async()=>{\n      try{const rr=await fetch(\'/api/jobs/\'+d.job_id);const dd=await rr.json();\n        if(dd.status===\'done\'){clearInterval(timer);const a=document.createElement(\'a\');a.className=\'btn\';a.href=\'/api/jobs/\'+d.job_id+\'/output/q\'+q;a.textContent=\'Download \'+q+\'p (MP4) - ready\';btn.replaceWith(a);}\n        else if(dd.status===\'error\'){clearInterval(timer);btn.disabled=false;btn.textContent=\'Download \'+q+\'p (MP4)\';setStatus(dd.error||\'Could not make that copy.\',true);}\n      }catch(e){}\n    },3000);\n  }catch(e){btn.disabled=false;btn.textContent=\'Download \'+q+\'p (MP4)\';setStatus(\'Network error. Please try again.\',true);}\n}\ndocument.querySelectorAll(\'.go\').forEach(btn=>btn.addEventListener(\'click\',async()=>{\n  const panel=btn.closest(\'.panel\'),tool=btn.dataset.tool;\n  const fd=new FormData();fd.append(\'tool\',tool);\n  const fileEl=panel.querySelector(\'.file\'),linkEl=panel.querySelector(\'.link\');\n  const file=fileEl&&fileEl.files[0],link=linkEl?linkEl.value.trim():\'\';\n  if(tool===\'downloader\'||tool===\'download\'||tool===\'picture\'||tool===\'live_picture\'){\n    if(!link){setStatus(\'Paste a fresh RedNote share link first.\',true);return;}\n    fd.append(\'link\',link);\n  }else if(tool===\'captions\'&&panel.querySelector(\'.srt\')&&panel.querySelector(\'.srt\').value.trim()){\n    if(!file){setStatus(\'Upload the video file to add your captions onto.\',true);return;}\n    fd.set(\'tool\',\'caption_add\');fd.append(\'file\',file);\n    fd.append(\'srt_text\',panel.querySelector(\'.srt\').value);\n  }else if(tool===\'caption_remove\'){\n    if(!file){setStatus(\'Choose a video file first.\',true);return;}\n    fd.append(\'file\',file);\n    {\n      fd.append(\'position\',panel.querySelector(\'.position\').value);\n      fd.append(\'method\',panel.querySelector(\'.method\').value);\n      [\'x\',\'y\',\'w\',\'h\'].forEach(k=>{const el=panel.querySelector(\'.box_\'+k);if(el)fd.append(\'box_\'+k,el.value);});\n    }\n  }else{\n    if(file)fd.append(\'file\',file);\n    else if(link)fd.append(\'link\',link);\n    else{setStatus(\'Paste a RedNote link or choose a video file first.\',true);return;}\n    const tr=panel.querySelector(\'.translate\');fd.append(\'translate\',tr&&tr.checked?\'1\':\'0\');\n    const burn=panel.querySelector(\'.burn\');fd.append(\'burn\',burn&&burn.checked?\'1\':\'0\');\n  }\n  currentBtn=btn;btn.disabled=true;$(\'result-card\').hidden=true;setStatus(\'Sending...\');\n  try{\n    const r=await fetch(\'/api/jobs\',{method:\'POST\',body:fd});const d=await r.json();\n    if(!r.ok){setStatus(d.error||\'Request failed.\',true);btn.disabled=false;return;}\n    setStatus(d.position>1?(\'Waiting in queue - position \'+d.position):\'Working...\');\n    clearInterval(pollTimer);pollTimer=setInterval(()=>poll(d.job_id),2500);poll(d.job_id);\n  }catch(e){setStatus(\'Network error. Please try again.\',true);btn.disabled=false;}\n}));\n\n</script>{% endblock %}\n',
}
app.jinja_loader = _DictLoader(_TEMPLATES)

# ---------------------------------------------------------------- job store
jobs = {}                     # id -> dict
jobs_lock = threading.Lock()
job_queue = Queue()
rate_hits = defaultdict(deque)   # ip -> deque[timestamps]
rate_lock = threading.Lock()

_model = None
_model_lock = threading.Lock()


def get_model():
    """Lazy-load faster-whisper once (keeps startup/health fast, saves RAM
    until the first job)."""
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel
            _model = WhisperModel(
                WHISPER_MODEL, device="cpu", compute_type="int8",
                cpu_threads=WHISPER_THREADS, num_workers=1,
            )
        return _model


def rate_limited(ip):
    now = time.time()
    with rate_lock:
        dq = rate_hits[ip]
        while dq and dq[0] < now - 3600:
            dq.popleft()
        if len(dq) >= RATE_LIMIT_PER_HOUR:
            return True
        dq.append(now)
        return False


def queue_position(job_id):
    """1-based position among queued jobs, or 0 if not queued."""
    with jobs_lock:
        queued = [j for j in sorted(jobs.values(), key=lambda x: x["created"])
                  if j["status"] == "queued"]
    for i, j in enumerate(queued, 1):
        if j["id"] == job_id:
            return i
    return 0


def set_job(job_id, **kw):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kw)


def cleanup_old_jobs():
    now = time.time()
    with jobs_lock:
        old = [jid for jid, j in jobs.items()
               if now - j["created"] > JOB_TTL_SECONDS
               and j["status"] in ("done", "error")]
        for jid in old:
            job = jobs.pop(jid, None)
            if job and job.get("output_dir"):
                shutil.rmtree(job["output_dir"], ignore_errors=True)


# ---------------------------------------------------------------- helpers
def extract_url(text):
    """Pull the first allowed RedNote URL out of pasted share text."""
    if not text:
        return None, "Please paste a RedNote video link."
    candidates = URL_RE.findall(text.strip())
    if not candidates:
        return None, "No link found in the text you pasted. Paste the full share text or the link itself."
    for raw in candidates:
        url = raw.rstrip(".,;:!?")
        host = (urlparse(url).hostname or "").lower()
        if host in ALLOWED_HOSTS or host.endswith(ALLOWED_HOST_SUFFIXES):
            return url, None
    return None, ("That link is not a RedNote/Xiaohongshu link. This tool only "
                  "works with RedNote links (xhslink.com or xiaohongshu.com).")


def friendly_download_error(stderr):
    s = (stderr or "").lower()
    if any(k in s for k in ("login", "sign in", "cookies", "403", "forbidden")):
        return ("RedNote would not give this video without login. The link may be "
                "old/expired or the note may be login-gated. Open the video in the "
                "RedNote app, tap Share -> Copy Link, and paste the fresh link.")
    if any(k in s for k in ("404", "not found", "removed", "deleted", "unavailable")):
        return ("This video could not be found. It may have been deleted, or the "
                "link has expired. Copy a fresh Share link from the RedNote app and try again.")
    if "no video" in s or "unsupported url" in s:
        return ("No video was found at that link. It may be a photo-only note. "
                "This tool can only transcribe notes that contain a video.")
    if "timed out" in s or "timeout" in s:
        return "Downloading the video timed out. Please try again in a minute."
    return ("The video could not be downloaded from that link. The link may be "
            "expired - copy a fresh Share -> Copy Link from the RedNote app and try again.")


def download_video(url, workdir, height=480):
    """Download with yt-dlp (lowest usable quality - we only need audio)."""
    out = os.path.join(workdir, "source.%(ext)s")
    cmd = [
        "yt-dlp", "--no-playlist", "--no-warnings", "--restrict-filenames",
        "-f", f"best[height<={height}]/best",
        "--max-filesize", "80M",
        "--socket-timeout", "30",
        "-o", out, url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Downloading the video timed out. Please try again in a minute.")
    files = [os.path.join(workdir, f) for f in os.listdir(workdir)
             if f.startswith("source.")]
    if proc.returncode != 0 or not files:
        # Fallback: newer r.rednote.com share links may not be understood
        # by yt-dlp; take the original MP4 straight from the note page.
        try:
            _imgs, vids = fetch_note_media(url)
        except Exception:
            vids = []
        for cand in vids:
            dest = os.path.join(workdir, "source.mp4")
            try:
                if _download_media(cand, dest, 80 * 1024 * 1024) > 8000:
                    return dest
            except Exception:
                continue
        raise RuntimeError(friendly_download_error(proc.stderr + proc.stdout))
    return files[0]


def extract_audio(src, workdir):
    wav = os.path.join(workdir, "audio.wav")
    cmd = ["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", "16000",
           "-f", "wav", wav]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not os.path.exists(wav) or os.path.getsize(wav) < 1000:
        raise RuntimeError("No audio track could be read from this video. "
                           "The video may have no sound, or the file may be damaged.")
    return wav


def run_whisper(wav, task="transcribe"):
    model = get_model()
    segments, info = model.transcribe(
        wav, task=task, beam_size=1, vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )
    out = []
    for seg in segments:            # generator: consume fully
        text = seg.text.strip()
        if text:
            out.append({"start": round(seg.start, 2),
                        "end": round(seg.end, 2), "text": text})
    return out, info



# ---------------------------------------------------------------- extra tools
def probe_video(path):
    """Return (width, height, duration) via ffprobe, or raise."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "stream=width,height", "-show_entries",
           "format=duration", "-of", "json", path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    import json as _json
    try:
        data = _json.loads(proc.stdout)
        st = data["streams"][0]
        return int(st["width"]), int(st["height"]), float(data["format"]["duration"])
    except Exception:
        raise RuntimeError("This file does not look like a readable video.")


def check_duration(duration):
    if duration and duration > MAX_DURATION_SEC:
        raise RuntimeError(f"Video is too long for this free tool "
                           f"(max {MAX_DURATION_SEC // 60} minutes).")


def segments_to_srt(segments):
    return "\n\n".join(
        f"{i}\n{fmt_ts(s['start'], True)} --> {fmt_ts(s['end'], True)}\n{s['text']}"
        for i, s in enumerate(segments, 1)) + "\n"


def segments_to_vtt(segments):
    body = "\n\n".join(
        f"{fmt_ts(s['start'])} --> {fmt_ts(s['end'])}\n{s['text']}"
        for s in segments)
    return "WEBVTT\n\n" + body + "\n"


def burn_captions(src, srt_path, out_path):
    """Burn SRT captions onto video (bottom, white text, black outline)."""
    style = ("FontName=DejaVu Sans,FontSize=18,PrimaryColour=&HFFFFFF,"
             "OutlineColour=&H000000,BorderStyle=1,Outline=2,Alignment=2,MarginV=24")
    # subtitles filter path must escape ':' and "'"
    esc = srt_path.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    cmd = ["ffmpeg", "-y", "-i", src,
           "-vf", f"subtitles='{esc}':force_style='{style}'",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
           "-c:a", "aac", "-movflags", "+faststart", out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError("Burning captions onto the video failed. "
                           "Try a shorter/smaller video.")


def caption_region(w, h, position, box):
    """Return (x, y, bw, bh) in pixels for a preset or custom % box."""
    if position == "custom" and box:
        x = int(w * box["x"] / 100); y = int(h * box["y"] / 100)
        bw = int(w * box["w"] / 100); bh = int(h * box["h"] / 100)
    elif position == "top":
        x, y, bw, bh = int(w * 0.05), int(h * 0.03), int(w * 0.90), int(h * 0.16)
    elif position == "middle":
        x, y, bw, bh = int(w * 0.05), int(h * 0.42), int(w * 0.90), int(h * 0.16)
    else:  # bottom (default)
        x, y, bw, bh = int(w * 0.05), int(h * 0.80), int(w * 0.90), int(h * 0.17)
    bw = max(16, min(bw, w - x)); bh = max(16, min(bh, h - y))
    return x, y, bw, bh


def remove_captions(src, out_path, position, method, box):
    """Blur or cover a caption area. This is NOT invisible AI removal:
    a blurred/covered patch remains visible, more so on busy backgrounds."""
    w, h, duration = probe_video(src)
    check_duration(duration)
    x, y, bw, bh = caption_region(w, h, position, box)
    if method == "cover":
        vf = f"drawbox=x={x}:y={y}:w={bw}:h={bh}:color=black@1:t=fill"
        cmd = ["ffmpeg", "-y", "-i", src, "-vf", vf]
    elif method == "crop":
        # Crop the caption band out entirely (changes aspect ratio).
        if position == "top":
            vf = f"crop={w}:{h - bh}:0:{bh}"
        elif position == "middle":
            raise RuntimeError("Crop only works for top/bottom captions. "
                               "Use blur or cover for middle captions.")
        else:
            vf = f"crop={w}:{h - bh}:0:0"
        cmd = ["ffmpeg", "-y", "-i", src, "-vf", vf]
    else:  # blur
        radius = max(2, min(12, bh // 4, bw // 4))
        fc = (f"[0:v]split[a][b];"
              f"[b]crop={bw}:{bh}:{x}:{y},"
              f"boxblur=luma_radius={radius}:luma_power=3:"
              f"chroma_radius={radius}:chroma_power=3[blur];"
              f"[a][blur]overlay={x}:{y}")
        cmd = ["ffmpeg", "-y", "-i", src, "-filter_complex", fc]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-movflags", "+faststart", out_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0 or not os.path.exists(out_path):
        raise RuntimeError("Caption removal processing failed. "
                           "Try a shorter/smaller video.")


def download_source_video(url, workdir):
    """Download the original source video file via yt-dlp.

    The source file normally has no added watermark (unlike in-app screen
    recordings). We do not bypass login/DRM/region protections: expired or
    login-gated links return a clear error."""
    # Metadata first: enforce duration cap before downloading.
    meta = subprocess.run(
        ["yt-dlp", "--no-playlist", "--no-warnings", "-J", url],
        capture_output=True, text=True, timeout=120)
    if meta.returncode != 0:
        raise RuntimeError(friendly_download_error(meta.stderr + meta.stdout))
    import json as _json
    try:
        info = _json.loads(meta.stdout)
        check_duration(info.get("duration"))
    except RuntimeError:
        raise
    except Exception:
        pass
    out = os.path.join(workdir, "video.%(ext)s")
    cmd = ["yt-dlp", "--no-playlist", "--no-warnings", "--restrict-filenames",
           "-f", "best[ext=mp4][height<=1080]/best[height<=1080]/best",
           "--merge-output-format", "mp4",
           "--max-filesize", f"{MAX_DOWNLOAD_MB}M",
           "--socket-timeout", "30", "-o", out, url]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Downloading the video timed out. Please try again.")
    files = [os.path.join(workdir, f) for f in os.listdir(workdir)
             if f.startswith("video.")]
    if proc.returncode != 0 or not files:
        raise RuntimeError(friendly_download_error(proc.stderr + proc.stdout))
    path = files[0]
    if os.path.getsize(path) > MAX_DOWNLOAD_MB * 1024 * 1024:
        raise RuntimeError(f"Video is larger than {MAX_DOWNLOAD_MB} MB, "
                           "the limit for this free tool.")
    return path




# ---------------------------------------------------------------- pictures
import html as _html
import urllib.request
import zipfile

MEDIA_HOST_SUFFIXES = (".xhscdn.com", ".xiaohongshu.com", ".rednote.com",
                       ".rednotecdn.com",
                       "xhscdn.com", "xiaohongshu.com", "rednotecdn.com")
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
VID_EXT = (".mp4", ".mov", ".m4v")


def _media_host_ok(url):
    host = (urlparse(url).hostname or "").lower()
    return any(host == suf.lstrip(".") or host.endswith(suf)
               for suf in MEDIA_HOST_SUFFIXES)


def parse_media_urls(text):
    """Extract candidate image/video CDN urls from note page HTML/JSON."""
    if not text:
        return [], []
    cleaned = _html.unescape(text).replace("\\u002F", "/").replace("\\/", "/")
    raw_urls = re.findall(r"https?://[^\s\"\'<>\\\\]+", cleaned)
    images, videos = [], []
    for u in raw_urls:
        u = u.rstrip(".,;:)]}")
        if not _media_host_ok(u):
            continue
        low = u.lower()
        path = urlparse(u).path.lower()
        if any(k in low for k in ("avatar", "icon", "logo", "emoji",
                                  "profile", "favicon")):
            continue
        if path.endswith(VID_EXT) or "sns-video" in low:
            if u not in videos:
                videos.append(u)
        elif path.endswith(IMG_EXT) or "sns-img" in low or "/ci." in low:
            if u not in images:
                images.append(u)
    return images, videos


def fetch_note_media(url):
    """Best-effort: fetch note page + yt-dlp metadata, collect media urls.
    Returns (images, videos). Raises RuntimeError with a clear message for
    expired/login-gated links. No login/protection bypass is attempted."""
    images, videos = [], []
    errors = []
    # 1) page HTML (contains imageList JSON for picture notes)
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120 Mobile Safari/537.36",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            final_url = resp.geturl()
            page = resp.read(3_000_000).decode("utf-8", "ignore")
        # Expired/invalid share links redirect to the homepage/login.
        # Only trust page media when we actually landed on a note page.
        fpath = urlparse(final_url).path
        if not re.search(r"/(explore|discovery/item|note)/[A-Za-z0-9]+", fpath):
            raise RuntimeError("redirected away from note (expired link?)")
        imgs, vids = parse_media_urls(page)
        images += [u for u in imgs if u not in images]
        videos += [u for u in vids if u not in videos]
    except Exception as e:
        errors.append(str(e))
    # 2) yt-dlp metadata (thumbnails + formats) as a second source
    try:
        meta = subprocess.run(
            ["yt-dlp", "--no-playlist", "--no-warnings", "-J", url],
            capture_output=True, text=True, timeout=120)
        if meta.returncode == 0:
            import json as _json
            info = _json.loads(meta.stdout)
            entries = info.get("entries") or [info]
            for entry in entries:
                for thumb in entry.get("thumbnails") or []:
                    u = thumb.get("url") or ""
                    if u and _media_host_ok(u) and u not in images:
                        images.append(u)
                for fmt in entry.get("formats") or []:
                    u = fmt.get("url") or ""
                    if u and _media_host_ok(u) and \
                            (fmt.get("ext") in ("mp4", "mov")) and u not in videos:
                        videos.append(u)
        else:
            errors.append(meta.stderr[-300:])
    except Exception as e:
        errors.append(str(e))
    if not images and not videos:
        raise RuntimeError(
            "No downloadable pictures were found at that link. The link may "
            "be expired or login-gated, or the note may not contain pictures. "
            "Open the note in the RedNote app, tap Share -> Copy Link, and "
            "paste the fresh link.")
    def _dedupe(urls):
        seen, out = set(), []
        for u in urls:
            key = urlparse(u).path
            if key not in seen:
                seen.add(key)
                out.append(u)
        return out
    return _dedupe(images)[:20], _dedupe(videos)[:10]


def _download_media(url, dest, max_bytes):
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/120 Mobile Safari/537.36",
        "Referer": "https://www.xiaohongshu.com/"})
    total = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(262144)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise RuntimeError("A media file was larger than the free "
                                   "tool limit and was skipped/stopped.")
            fh.write(chunk)
    return total


def _ext_for(url, default):
    path = urlparse(url).path.lower()
    for ext in IMG_EXT + VID_EXT:
        if path.endswith(ext):
            return ext
    return default


def build_media_zip(url, mode, workdir, outdir):
    """mode='picture': images zip. mode='live': motion MP4s + stills zip."""
    images, videos = fetch_note_media(url)
    if mode == "live" and not videos:
        raise RuntimeError(
            "No live picture (motion/video part) was found in this note. It "
            "may contain only still pictures, or the live part is not "
            "provided by the source. Try the Picture Download tool instead.")
    if mode == "picture" and not images:
        raise RuntimeError(
            "No downloadable pictures were found in this note. It may be a "
            "video-only note - try Video Download instead.")
    zip_name = "rednote-live-pictures.zip" if mode == "live" else "rednote-pictures.zip"
    zip_path = os.path.join(outdir, zip_name)
    saved, total = [], 0
    cap = MAX_DOWNLOAD_MB * 1024 * 1024
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        plan = []
        if mode == "live":
            plan += [(u, f"live-{i:02d}{_ext_for(u, '.mp4')}") for i, u in enumerate(videos, 1)]
            plan += [(u, f"still-{i:02d}{_ext_for(u, '.jpg')}") for i, u in enumerate(images, 1)]
        else:
            plan += [(u, f"picture-{i:02d}{_ext_for(u, '.jpg')}") for i, u in enumerate(images, 1)]
        for u, name in plan:
            tmp = os.path.join(workdir, name)
            try:
                size = _download_media(u, tmp, cap - total)
            except Exception:
                continue  # skip individual failures, report count honestly
            if size < 8000:      # likely an error/placeholder response
                continue
            total += size
            zf.write(tmp, name)
            saved.append(name)
            if total >= cap:
                break
    if not saved:
        raise RuntimeError("The media files could not be downloaded from the "
                           "source. The link may have expired - copy a fresh "
                           "Share link and try again.")
    return zip_path, zip_name, saved




def fetch_original_video_url(url):
    """The mobile page plays a watermarked 720p H.264 copy, but the note
    data also carries consumer.originVideoKey: the creator's original file
    on sns-video-bd.xhscdn.com, with NO RedNote watermark and usually much
    higher resolution. Return that URL, or None."""
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 "
                          "(KHTML, like Gecko) Chrome/120 Mobile Safari/537.36",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            final_url = resp.geturl()
            page = resp.read(3_000_000).decode("utf-8", "ignore")
        if not re.search(r"/(explore|discovery/item|note)/[A-Za-z0-9]+",
                         urlparse(final_url).path):
            return None
        m = re.search(r'"originVideoKey"\s*:\s*"([^"]+)"', page)
        if not m:
            return None
        key = m.group(1).replace("\\u002F", "/").replace("\\/", "/")
        if not re.fullmatch(r"[A-Za-z0-9/_.\-]+", key):
            return None
        return "https://sns-video-bd.xhscdn.com/" + key.lstrip("/")
    except Exception:
        return None


def make_quality_variant(src, dest, target_short):
    """Downscale so the short side is target_short px (720p/1080p/...)."""
    w, h, _dur = probe_video(src)
    if min(w, h) <= target_short:
        return False
    scale = (f"scale={target_short}:-2" if w <= h
             else f"scale=-2:{target_short}")
    # ultrafast + few threads: free hosts have ~512 MB RAM; heavier
    # settings got the app killed (OOM) while encoding 4K originals.
    cmd = ["ffmpeg", "-y", "-threads", "2", "-i", src, "-vf", scale,
           "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
           "-threads", "2",
           "-c:a", "aac", "-movflags", "+faststart", dest]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return proc.returncode == 0 and os.path.exists(dest) \
        and os.path.getsize(dest) > 8000


def build_downloader_outputs(url, workdir, outdir):
    """One downloader for video + pictures + live pictures.

    Returns (outputs, summary): outputs maps key -> (path, filename) with
    keys video / pictures / live. Whatever the note contains is included.
    """
    images, media_videos = [], []
    try:
        images, media_videos = fetch_note_media(url)
    except RuntimeError:
        pass
    video_path = None
    # 1) Creator's original file first: no watermark, highest quality.
    original_url = fetch_original_video_url(url)
    if original_url:
        dest = os.path.join(workdir, "video-original.mp4")
        try:
            # Originals can be large (often 50-150 MB); cap at 250 MB.
            if _download_media(original_url, dest, 250 * 1024 * 1024) > 8000:
                video_path = dest
        except Exception:
            video_path = None
    # 2) Fallback: yt-dlp / page stream (may carry the watermark).
    if not video_path:
        try:
            video_path = download_source_video(url, workdir)
        except RuntimeError:
            pass
    if not video_path and media_videos:
        # yt-dlp may not know the newer rednote.com share domain; the note
        # page itself carries the original MP4 on the RedNote CDN.
        for cand in media_videos:
            dest = os.path.join(workdir, "video-direct.mp4")
            try:
                size = _download_media(cand, dest,
                                       MAX_DOWNLOAD_MB * 1024 * 1024)
                if size > 8000:
                    video_path = dest
                    break
            except Exception:
                continue
    if not video_path and not images and not media_videos:
        raise RuntimeError(
            "Nothing could be downloaded from that link. It may be expired "
            "or login-gated. Open the note in the RedNote app, tap Share -> "
            "Copy Link, and paste the fresh link.")
    outputs, summary = {}, {"video": False, "pictures": 0, "live": 0}
    cap = MAX_DOWNLOAD_MB * 1024 * 1024
    if video_path:
        final = os.path.join(outdir, "rednote-video.mp4")
        shutil.copyfile(video_path, final)
        try:
            vw, vh, _vd = probe_video(video_path)
        except Exception:
            vw = vh = 0
        label = (f"rednote-video-original-{vw}x{vh}.mp4" if vw
                 else "rednote-video.mp4")
        outputs["video"] = (final, label)
        summary["video"] = True
        summary["width"], summary["height"] = vw, vh
        # Quality choices below the original short side, e.g. a 2160x3840
        # original yields 1440 / 1080 / 720 / 540 buttons. They are made
        # ON DEMAND when the visitor taps one (tool=quality job): encoding
        # all of them upfront OOM-killed the app on the 512 MB free host.
        summary["qualities"] = [t for t in (1440, 1080, 720, 540)
                                if vw and min(vw, vh) > t]
    # Live-picture motion files only when there is no main video; for a
    # video note the page stream is just the watermarked copy of it.
    live_videos = media_videos if not video_path else []
    def make_zip(zip_name, plan):
        zip_path = os.path.join(outdir, zip_name)
        saved, total = [], 0
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for u, name in plan:
                tmp = os.path.join(workdir, name)
                try:
                    size = _download_media(u, tmp, cap - total)
                except Exception:
                    continue
                if size < 8000:
                    continue
                total += size
                zf.write(tmp, name)
                saved.append(name)
                if total >= cap:
                    break
        return (zip_path, saved) if saved else (None, [])
    if images:
        plan = [(u, f"picture-{i:02d}{_ext_for(u, '.jpg')}")
                for i, u in enumerate(images, 1)]
        zp, saved = make_zip("rednote-pictures.zip", plan)
        if zp:
            outputs["pictures"] = (zp, "rednote-pictures.zip")
            summary["pictures"] = len(saved)
    if live_videos:
        plan = [(u, f"live-{i:02d}{_ext_for(u, '.mp4')}")
                for i, u in enumerate(live_videos, 1)]
        plan += [(u, f"still-{i:02d}{_ext_for(u, '.jpg')}")
                 for i, u in enumerate(images, 1)]
        zp, saved = make_zip("rednote-live-pictures.zip", plan)
        if zp:
            outputs["live"] = (zp, "rednote-live-pictures.zip")
            summary["live"] = len([n for n in saved if n.startswith("live-")])
    if not outputs:
        raise RuntimeError(
            "The media files could not be downloaded from the source. The "
            "link may have expired - copy a fresh Share link and try again.")
    return outputs, summary



def process_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        job["status"] = "working"
        kind, payload, translate = job["kind"], job["payload"], job["translate"]
    workdir = tempfile.mkdtemp(prefix="rnt_")
    outdir = tempfile.mkdtemp(prefix="rnt_out_")
    set_job(job_id, output_dir=outdir)
    upload_dir = None
    try:
        # ---- resolve source file for kinds that need one
        src = None
        if kind in ("link", "captions_link"):
            set_job(job_id, stage="Downloading video from RedNote...")
            src = download_video(payload["url"], workdir,
                                 height=720 if payload.get("burn") else 480)
        elif kind in ("upload", "captions_upload", "caption_add", "caption_remove"):
            src = payload["path"]
            upload_dir = os.path.dirname(src)

        if kind == "downloader":
            set_job(job_id, stage="Checking what this note contains "
                                 "(video / pictures / live pictures)...")
            outputs, summary = build_downloader_outputs(
                payload["url"], workdir, outdir)
            first_key = next(iter(outputs))
            set_job(job_id, status="done", stage="Done",
                    outputs={k: {"path": v[0], "name": v[1]}
                             for k, v in outputs.items()},
                    output_path=outputs[first_key][0],
                    output_name=outputs[first_key][1],
                    result={"type": "downloader", "summary": summary,
                            "note": "Download what this note contains below. "
                                    "Files are the originals as provided by "
                                    "the source (normally no added watermark; "
                                    "if the source itself has one, it stays). "
                                    "Deleted from the server after about an hour."})
            return

        if kind == "quality":
            target = int(payload["target"])
            set_job(job_id, stage=f"Making the {target}p copy, "
                                  "please wait...")
            final = os.path.join(outdir, f"rednote-video-{target}p.mp4")
            if not make_quality_variant(payload["path"], final, target):
                raise RuntimeError(
                    f"The {target}p copy could not be made. "
                    "The original download above still works.")
            set_job(job_id, status="done", stage="Done",
                    output_path=final,
                    output_name=f"rednote-video-{target}p.mp4",
                    outputs={f"q{target}": {
                        "path": final,
                        "name": f"rednote-video-{target}p.mp4"}},
                    result={"type": "quality",
                            "note": f"{target}p copy ready below."})
            return

        if kind == "caption_remove":
            set_job(job_id, stage="Blurring/covering the caption area...")
            final = os.path.join(outdir, "video-captions-removed.mp4")
            remove_captions(src, final, payload.get("position", "bottom"),
                            payload.get("method", "blur"), payload.get("box"))
            set_job(job_id, status="done", stage="Done",
                    output_path=final,
                    output_name="video-captions-removed.mp4",
                    outputs={"mp4": {"path": final,
                                     "name": "video-captions-removed.mp4"}},
                    result={"type": "caption_remove",
                            "note": "Caption area was blurred/covered. This "
                                    "is not invisible removal - a patch may "
                                    "still be visible depending on the background."})
            return

        if kind == "caption_add" and payload.get("srt_text"):
            set_job(job_id, stage="Burning your captions onto the video...")
            w, h, duration = probe_video(src)
            check_duration(duration)
            srt_path = os.path.join(workdir, "captions.srt")
            with open(srt_path, "w", encoding="utf-8") as fh:
                fh.write(payload["srt_text"])
            final = os.path.join(outdir, "video-with-captions.mp4")
            burn_captions(src, srt_path, final)
            set_job(job_id, status="done", stage="Done",
                    output_path=final, output_name="video-with-captions.mp4",
                    outputs={"mp4": {"path": final,
                                     "name": "video-with-captions.mp4"}},
                    result={"type": "caption_add",
                            "note": "Your captions were burned onto the video."})
            return

        # ---- transcription-based kinds: link/upload/captions_*/caption_add(auto)
        set_job(job_id, stage="Extracting audio...")
        wav = extract_audio(src, workdir)
        set_job(job_id, stage="Transcribing speech (this can take a minute)...")
        segments, info = run_whisper(wav, "transcribe")
        if not segments:
            raise RuntimeError("No speech was detected in this video, so there "
                               "is no transcript/captions to show.")
        result = {
            "type": "transcript",
            "language": info.language,
            "duration": round(info.duration, 1) if info.duration else None,
            "segments": segments,
            "text": " ".join(sg["text"] for sg in segments),
            "translation": None,
        }
        if translate and info.language != "en":
            set_job(job_id, stage="Translating to English...")
            try:
                tsegs, _ = run_whisper(wav, "translate")
                if tsegs:
                    result["translation"] = " ".join(sg["text"] for sg in tsegs)
            except Exception:
                result["translation"] = None

        if kind in ("captions_link", "captions_upload", "caption_add") \
                and payload.get("burn"):
            set_job(job_id, stage="Burning captions onto the video...")
            srt_path = os.path.join(workdir, "captions.srt")
            with open(srt_path, "w", encoding="utf-8") as fh:
                fh.write(segments_to_srt(segments))
            # burn needs a video stream; uploaded audio-only files cannot burn
            try:
                probe_video(src)
            except RuntimeError:
                raise RuntimeError("Captions were generated, but burn-in needs "
                                   "a video file (this looks like audio only). "
                                   "Download the .srt/.vtt instead.")
            final = os.path.join(outdir, "video-with-captions.mp4")
            burn_captions(src, srt_path, final)
            set_job(job_id, output_path=final,
                    output_name="video-with-captions.mp4",
                    outputs={"mp4": {"path": final,
                                     "name": "video-with-captions.mp4"}})
            result["type"] = "captions"
        set_job(job_id, status="done", stage="Done", result=result)
    except RuntimeError as e:
        set_job(job_id, status="error", stage="Error", error=str(e))
    except Exception as e:  # never invent output; report honestly
        set_job(job_id, status="error", stage="Error",
                error=f"Something went wrong: {type(e).__name__}. "
                      "Please try again with a shorter/smaller video.")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
        if upload_dir:
            shutil.rmtree(upload_dir, ignore_errors=True)

def worker_loop():
    while True:
        job_id = job_queue.get()
        try:
            process_job(job_id)
        finally:
            job_queue.task_done()
            cleanup_old_jobs()


threading.Thread(target=worker_loop, daemon=True, name="transcribe-worker").start()


def new_job(kind, payload, translate):
    job_id = uuid.uuid4().hex[:12]
    with jobs_lock:
        jobs[job_id] = {"id": job_id, "kind": kind, "payload": payload,
                        "translate": translate, "status": "queued",
                        "stage": "Waiting in queue...", "created": time.time(),
                        "result": None, "error": None,
                        "output_path": None, "output_name": None,
                        "outputs": {},
                        "output_dir": None}
    job_queue.put(job_id)
    return job_id



# ---------------------------------------------------------------- tool pages
# Each tool has its own SEO URL so Google searches land directly on the tool.
TOOLS = {
    "rednote-video-transcript": {
        "tool": "transcript", "input": "link_or_upload",
        "name": "RedNote Video Transcript",
        "title": "RedNote Video Transcript - Free Xiaohongshu Video to Text Online",
        "h1": "RedNote Video Transcript",
        "desc": "Paste a RedNote (Xiaohongshu) video link and get a free "
                "transcript with timestamps. 100% free, no login, no sign-up. "
                "Copy or download .txt/.srt/.vtt, English translation included.",
        "intro": "Paste your RedNote video link below and press Transcribe. "
                 "That is all - no account, no payment.",
        "button": "Transcribe",
        "placeholder": "Paste RedNote link here...",
    },
    "rednote-video-downloader-without-watermark": {
        "tool": "downloader", "input": "link",
        "name": "RedNote Downloader Without Watermark",
        "title": "RedNote Downloader Without Watermark - Video, Picture & Live Picture",
        "h1": "RedNote Downloader Without Watermark",
        "desc": "Download RedNote (Xiaohongshu) video, pictures and live "
                "pictures without watermark, free and with no login. Paste "
                "one share link and download whatever the note contains.",
        "intro": "Paste a fresh RedNote share link (Share -> Copy Link in "
                 "the app) and press Download. Whatever the note contains "
                 "appears below: Video (MP4), Pictures, and Live Pictures.",
        "button": "Download",
        "placeholder": "Paste RedNote link here...",
        "contains": ["Video (MP4)", "Pictures", "Live Pictures"],
    },
    "add-captions-to-video": {
        "tool": "captions", "input": "link_or_upload",
        "name": "Add Captions to Video",
        "title": "Add Captions to Video Online Free - Generate & Burn Subtitles",
        "h1": "Add Captions to Video",
        "desc": "Generate captions/subtitles for a video and burn them onto "
                "it online, 100% free, no login. Download .srt/.vtt or the "
                "finished MP4 with captions.",
        "intro": "Paste a RedNote link or upload your video, then press Add "
                 "Captions. Captions are generated automatically and burned "
                 "onto the video; subtitle files are included too.",
        "button": "Add Captions",
        "placeholder": "Paste RedNote link here, or upload a video below...",
    },
    "remove-captions-from-video": {
        "tool": "caption_remove", "input": "upload",
        "name": "Remove Captions from Video",
        "title": "Remove Captions from Video Online Free - Blur/Cover Subtitles",
        "h1": "Remove Captions from Video",
        "desc": "Remove burned-in captions/subtitles from a video online, "
                "100% free, no login. Blur, cover, or crop the caption area "
                "and download the MP4.",
        "intro": "Upload your video and press Remove Captions. Honest note: "
                 "the caption area is blurred/covered/cropped - it is not "
                 "invisible AI removal, and a patch may remain depending on "
                 "the background.",
        "button": "Remove Captions",
        "placeholder": "",
    },
}
TOOL_ORDER = list(TOOLS.keys())
# SEO aliases: picture/live searches land on the SAME downloader page,
# with that section highlighted - not separate tools.
TOOL_ALIASES = {
    "rednote-picture-downloader": ("rednote-video-downloader-without-watermark",
                                   "Pictures"),
    "rednote-live-picture-downloader": ("rednote-video-downloader-without-watermark",
                                        "Live Pictures"),
}


def tool_cards(exclude=None):
    return [{"slug": slug, "name": TOOLS[slug]["name"],
             "desc": TOOLS[slug]["desc"]}
            for slug in TOOL_ORDER if slug != exclude]


# ---------------------------------------------------------------- pages
@app.route("/")
def index():
    return render_template("index.html", max_mb=MAX_UPLOAD_MB, page="home",
                           tools=tool_cards())


@app.route("/<slug>")
def tool_page(slug):
    highlight = None
    main_slug = slug
    if slug in TOOL_ALIASES:
        main_slug, highlight = TOOL_ALIASES[slug]
    cfg = TOOLS.get(main_slug)
    if not cfg:
        abort(404)
    return render_template("tool.html", cfg=cfg, slug=main_slug,
                           highlight=highlight,
                           max_mb=MAX_UPLOAD_MB, page=main_slug,
                           others=tool_cards(exclude=main_slug))


@app.route("/guide")
def guide():
    return render_template("guide.html", page="guide")


@app.route("/faq")
def faq():
    return render_template("faq.html", page="faq")


@app.route("/about")
def about():
    return render_template("about.html", page="about")


@app.route("/contact")
def contact():
    return render_template("contact.html", page="contact",
                           contact_email=CONTACT_EMAIL)


@app.route("/privacy")
def privacy():
    return render_template("privacy.html", page="privacy")


@app.route("/terms")
def terms():
    return render_template("terms.html", page="terms")


@app.route("/healthz")
def healthz():
    return jsonify(ok=True, model=WHISPER_MODEL,
                   queued=job_queue.qsize()), 200


@app.route("/robots.txt")
def robots():
    base = request.url_root.rstrip("/")
    return Response(f"User-agent: *\nAllow: /\nSitemap: {base}/sitemap.xml\n",
                    mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap():
    base = request.url_root.rstrip("/")
    paths = ["/"] + ["/" + slug for slug in TOOL_ORDER] + \
            ["/" + slug for slug in TOOL_ALIASES] + \
            ["/guide", "/faq", "/about", "/contact", "/privacy", "/terms"]
    urls = "".join(f"<url><loc>{base}{p}</loc></url>" for p in paths)
    return Response('<?xml version="1.0" encoding="UTF-8"?>'
                    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                    f"{urls}</urlset>", mimetype="application/xml")


# ---------------------------------------------------------------- API
@app.route("/api/jobs", methods=["POST"])
def create_job():
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "?").split(",")[0].strip()
    tool = request.form.get("tool", "transcript")   # transcript|captions|download|caption_add|caption_remove
    translate = request.form.get("translate", "1") == "1"
    burn = request.form.get("burn", "0") == "1"

    def save_upload():
        f = request.files["file"]
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED_EXT:
            return None, (jsonify(error="That file type is not supported. Upload a video "
                                        "file such as MP4, MOV, MKV or WebM."), 400)
        tmpdir = tempfile.mkdtemp(prefix="rnt_up_")
        path = os.path.join(tmpdir, "upload" + ext)
        f.save(path)
        if os.path.getsize(path) == 0:
            shutil.rmtree(tmpdir, ignore_errors=True)
            return None, (jsonify(error="The uploaded file was empty."), 400)
        return path, None

    has_file = "file" in request.files and request.files["file"].filename

    # validate first, rate-limit only accepted jobs
    if tool in ("downloader", "download", "picture", "live_picture"):
        url, err = extract_url(request.form.get("link", ""))
        if err:
            return jsonify(error=err), 400
        if rate_limited(ip):
            return jsonify(error="Too many requests from your connection. "
                                 "Please wait a while and try again."), 429
        job_id = new_job("downloader", {"url": url}, False)
        return jsonify(job_id=job_id, position=queue_position(job_id)), 202

    if tool == "quality":
        # Make one smaller copy from a finished downloader job's original.
        try:
            target = int(request.form.get("target", "0"))
        except ValueError:
            target = 0
        if target not in (1440, 1080, 720, 540):
            return jsonify(error="Choose a quality: 1440, 1080, 720 or 540."), 400
        with jobs_lock:
            src_job = jobs.get(request.form.get("job_id", ""))
            src_path = None
            if src_job and src_job.get("status") == "done":
                src_path = (src_job.get("outputs") or {}).get(
                    "video", {}).get("path")
        if not src_path or not os.path.exists(src_path):
            return jsonify(error="That download has expired. Paste the "
                                 "link again."), 400
        if rate_limited(ip):
            return jsonify(error="Too many requests from your connection. "
                                 "Please wait a while and try again."), 429
        job_id = new_job("quality", {"path": src_path, "target": target},
                         False)
        return jsonify(job_id=job_id, position=queue_position(job_id)), 202

    if tool in ("caption_add", "caption_remove"):
        if not has_file:
            return jsonify(error="Upload a video file for this tool."), 400
        if rate_limited(ip):
            return jsonify(error="Too many requests from your connection. "
                                 "Please wait a while and try again."), 429
        path, err_resp = save_upload()
        if err_resp:
            return err_resp
        if tool == "caption_remove":
            box = None
            if request.form.get("position") == "custom":
                try:
                    box = {k: max(0, min(100, float(request.form.get("box_" + k, 0))))
                           for k in ("x", "y", "w", "h")}
                    if box["w"] < 2 or box["h"] < 2:
                        raise ValueError
                except (TypeError, ValueError):
                    shutil.rmtree(os.path.dirname(path), ignore_errors=True)
                    return jsonify(error="Custom box needs x/y/width/height as "
                                         "percentages (width/height at least 2%)."), 400
            job_id = new_job("caption_remove",
                             {"path": path,
                              "position": request.form.get("position", "bottom"),
                              "method": request.form.get("method", "blur"),
                              "box": box}, False)
        else:
            srt_text = request.form.get("srt_text", "").strip()
            if srt_text and "-->" not in srt_text:
                shutil.rmtree(os.path.dirname(path), ignore_errors=True)
                return jsonify(error="Pasted captions must be in SRT format "
                                     "(with --> timestamps), or leave the box "
                                     "empty to auto-generate captions."), 400
            job_id = new_job("caption_add",
                             {"path": path, "srt_text": srt_text or None,
                              "burn": True}, False)
        return jsonify(job_id=job_id, position=queue_position(job_id)), 202

    # transcript / captions: link or upload
    if has_file:
        if rate_limited(ip):
            return jsonify(error="Too many requests from your connection. "
                                 "Please wait a while and try again."), 429
        path, err_resp = save_upload()
        if err_resp:
            return err_resp
        kind = "captions_upload" if tool == "captions" else "upload"
        job_id = new_job(kind, {"path": path, "burn": burn}, translate)
        return jsonify(job_id=job_id, position=queue_position(job_id)), 202

    url, err = extract_url(request.form.get("link", ""))
    if err:
        return jsonify(error=err), 400
    if rate_limited(ip):
        return jsonify(error="Too many requests from your connection. "
                             "Please wait a while and try again."), 429
    kind = "captions_link" if tool == "captions" else "link"
    job_id = new_job(kind, {"url": url, "burn": burn}, translate)
    return jsonify(job_id=job_id, position=queue_position(job_id)), 202


@app.route("/api/jobs/<job_id>")
def job_status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            abort(404)
        data = {"id": job["id"], "status": job["status"], "stage": job["stage"],
                "error": job["error"], "result": job["result"],
                "has_output": bool(job.get("output_path")),
                "output_name": job.get("output_name"),
                "outputs": [{"key": k, "name": v["name"]}
                            for k, v in (job.get("outputs") or {}).items()]}
    data["position"] = queue_position(job_id) if data["status"] == "queued" else 0
    return jsonify(data)


def fmt_ts(sec, srt=False):
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    sep = "," if srt else "."
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@app.route("/api/jobs/<job_id>/download")
def job_download(job_id):
    fmt = request.args.get("format", "txt")
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["status"] != "done" or not job["result"]:
            abort(404)
        result = job["result"]
    if fmt == "srt":
        body = segments_to_srt(result["segments"])
        name, mime = "captions.srt", "application/x-subrip"
    elif fmt == "vtt":
        body = segments_to_vtt(result["segments"])
        name, mime = "captions.vtt", "text/vtt; charset=utf-8"
    else:
        lines = [f"[{fmt_ts(s['start'])}] {s['text']}" for s in result["segments"]]
        body = "\n".join(lines)
        if result.get("translation"):
            body += "\n\n--- English translation ---\n" + result["translation"]
        body += "\n"
        name, mime = "transcript.txt", "text/plain; charset=utf-8"
    return Response(body, mimetype=mime,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.route("/api/jobs/<job_id>/output")
@app.route("/api/jobs/<job_id>/output/<key>")
def job_output(job_id, key=None):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job or job["status"] != "done":
            abort(404)
        outputs = job.get("outputs") or {}
        if key and key in outputs:
            path, name = outputs[key]["path"], outputs[key]["name"]
        elif job.get("output_path"):
            path, name = job["output_path"], job["output_name"] or "video.mp4"
        else:
            abort(404)
    if not os.path.exists(path):
        abort(404)
    from flask import send_file
    mime = "application/zip" if name.endswith(".zip") else "video/mp4"
    return send_file(path, as_attachment=True, download_name=name, mimetype=mime)


@app.errorhandler(413)
def too_large(_e):
    return jsonify(error=f"File is too large. Maximum upload size is {MAX_UPLOAD_MB} MB."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT)
