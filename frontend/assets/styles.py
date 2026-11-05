"""
Design System and Custom CSS Styles for Streamlit Frontend
"""

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --primary: #6366f1;
    --primary-hover: #4f46e5;
    --primary-light: #e0e7ff;
    --bg-dark: #0f172a;
    --bg-card: #1e293b;
    --border-card: #334155;
    --text-main: #f8fafc;
    --text-muted: #94a3b8;
    --accent-emerald: #10b981;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Glassmorphism Card Container */
.ats-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.8) 100%);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
    box-shadow: 0 10px 30px -10px rgba(0, 0, 0, 0.5);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

.ats-card:hover {
    border-color: rgba(99, 102, 241, 0.3);
    box-shadow: 0 14px 34px -10px rgba(99, 102, 241, 0.25);
    transform: translateY(-2px);
}

/* Hero Badge */
.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(99, 102, 241, 0.15);
    border: 1px solid rgba(99, 102, 241, 0.35);
    color: #a5b4fc;
    font-size: 0.82rem;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 9999px;
    margin-bottom: 12px;
    letter-spacing: 0.02em;
}

/* Overall Score Display Box */
.score-hero-box {
    text-align: center;
    padding: 30px 20px;
    border-radius: 20px;
    background: radial-gradient(circle at center, rgba(99, 102, 241, 0.15) 0%, rgba(15, 23, 42, 0.6) 70%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    margin-bottom: 24px;
}

.score-number {
    font-size: 4rem;
    font-weight: 800;
    line-height: 1;
    margin-bottom: 8px;
    letter-spacing: -0.04em;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.score-label {
    font-size: 0.95rem;
    color: #94a3b8;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}

/* Progress Pill Bars */
.progress-container {
    background: rgba(51, 65, 85, 0.6);
    border-radius: 9999px;
    height: 10px;
    width: 100%;
    overflow: hidden;
    margin: 8px 0;
}

.progress-fill {
    height: 100%;
    border-radius: 9999px;
    transition: width 1s ease-in-out;
}

/* Skill Tags & Badges */
.skill-tag {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 8px;
    font-size: 0.85rem;
    font-weight: 600;
    margin: 4px;
    border: 1px solid transparent;
}

.tag-matched {
    background: rgba(16, 185, 129, 0.12);
    border-color: rgba(16, 185, 129, 0.3);
    color: #34d399;
}

.tag-missing {
    background: rgba(244, 63, 94, 0.12);
    border-color: rgba(244, 63, 94, 0.3);
    color: #fb7185;
}

.tag-neutral {
    background: rgba(148, 163, 184, 0.1);
    border-color: rgba(148, 163, 184, 0.25);
    color: #cbd5e1;
}

/* Issue Detail Cards */
.issue-card {
    border-left: 4px solid var(--accent-rose);
    background: rgba(30, 41, 59, 0.8);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 14px;
}

.issue-card-moderate {
    border-left-color: var(--accent-amber);
}

.issue-card-low {
    border-left-color: var(--primary);
}

.issue-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 4px;
}

.code-box {
    background: #090d16;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 12px 14px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84rem;
    color: #e2e8f0;
    margin: 8px 0;
    white-space: pre-wrap;
}

/* Custom Status Dots */
.status-indicator {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 6px;
}
.dot-green { background-color: #10b981; box-shadow: 0 0 8px #10b981; }
.dot-yellow { background-color: #f59e0b; box-shadow: 0 0 8px #f59e0b; }
.dot-red { background-color: #ef4444; box-shadow: 0 0 8px #ef4444; }
</style>
"""

