// src/components/SkillReviewPanel.tsx
//
// CAP-05 UI (D-11/D-12): SOP paste -> "Draft with twin" (POST /skills/draft,
// text only, never persisted) -> FrontmatterFields (name/description/
// when_to_use) + ProcedureEditor, edited by the developer -> Save Skill
// (POST /skills/save, gated by the backend's validate_skill_frontmatter) or
// Discard Draft. Standalone window (480x560, UI-SPEC).
//
// No YAML parser is added client-side (UI-SPEC threat register T-05-SC: no
// new npm packages this phase) — the drafted markdown's frontmatter is split
// out with small regexes. The parser is deliberately FENCE-TOLERANT: the 3B
// frequently wraps its whole output in a ```yaml code fence and omits the ---
// delimiters, so parseDraftMarkdown strips a leading fence and, when there is
// no --- block, recovers the three scalars from bare `key:` lines anywhere in
// the text (mirroring the backend's capture/skill_draft.py _strip_code_fence +
// parse_frontmatter_fields). Without this the review fields come back blank and
// Save Skill stays disabled on real model output.
import React, { useState } from 'react';
import '../design-tokens.css';
import { DEV_ID } from '../devId';
import { useT } from '../i18n';
import type { StringKey } from '../i18n';

// The backend's skill-validation 422 returns these 4 fixed English strings;
// map each to a localized key and fall back to the raw message for any
// future/unknown validation string.
const FIELD_ERROR_KEYS: Record<string, StringKey> = {
  'name must be lowercase letters/numbers/hyphens only, no leading/trailing hyphen': 'skErrNameFormat',
  'name must be <= 64 characters': 'skErrNameLength',
  "name must exactly match the skill's parent folder name": 'skErrNameFolder',
  'description must be <= 1024 characters': 'skErrDescLength',
};

interface DraftFields {
  name: string;
  description: string;
  whenToUse: string;
  body: string;
}

// Strip a leading fenced-code wrapper (```yaml / ```markdown / ```) and the
// matching trailing fence, plus surrounding whitespace. Mirrors the backend's
// capture/skill_draft.py `_strip_code_fence` so the two parsers cannot drift.
function stripCodeFence(text: string): string {
  let s = (text || '').trim();
  if (s.startsWith('```')) {
    const firstNewline = s.indexOf('\n');
    if (firstNewline !== -1) s = s.slice(firstNewline + 1);
    if (s.trimEnd().endsWith('```')) s = s.trimEnd().slice(0, -3);
    s = s.trim();
  }
  return s;
}

function grabField(src: string, key: string): string {
  const m = src.match(new RegExp(`^${key}:\\s*(.*)$`, 'm'));
  if (!m) return '';
  return m[1].trim().replace(/^["']|["']$/g, '');
}

function parseDraftMarkdown(markdown: string): DraftFields {
  const stripped = stripCodeFence(markdown);

  // Preferred shape: a real `---`-delimited frontmatter block (what the
  // backend's compose_skill_markdown emits, and what a well-behaved model
  // produces). Body is everything after the closing delimiter.
  const fenced = stripped.match(/^---\s*\n([\s\S]*?)\n---\s*\n?([\s\S]*)$/);
  if (fenced) {
    return {
      name: grabField(fenced[1], 'name'),
      description: grabField(fenced[1], 'description'),
      whenToUse: grabField(fenced[1], 'when_to_use'),
      body: (fenced[2] || '').trim(),
    };
  }

  // Fallback: no `---` delimiters (the 3B commonly emits a ```yaml block whose
  // frontmatter and `## Procedure` body share one fence). Recover the three
  // scalars from bare `key:` lines anywhere in the text; take the body as the
  // first markdown heading onward, else whatever follows the last `key:` line.
  const name = grabField(stripped, 'name');
  const description = grabField(stripped, 'description');
  const whenToUse = grabField(stripped, 'when_to_use');

  let body = stripped;
  if (name || description || whenToUse) {
    const headingIdx = stripped.search(/^\s*#{1,6}\s/m);
    if (headingIdx !== -1) {
      body = stripped.slice(headingIdx).trim();
    } else {
      const keyLineRe = /^(?:name|description|when_to_use):.*$/gm;
      let lastEnd = -1;
      let m: RegExpExecArray | null;
      while ((m = keyLineRe.exec(stripped)) !== null) lastEnd = m.index + m[0].length;
      body = lastEnd !== -1 ? stripped.slice(lastEnd).trim() : stripped;
    }
  }

  return { name, description, whenToUse, body };
}

function buildSkillMarkdown(fields: DraftFields): string {
  return `---\nname: ${fields.name}\ndescription: ${fields.description}\nwhen_to_use: ${fields.whenToUse}\n---\n\n${fields.body}\n`;
}

const SkillReviewPanel: React.FC = () => {
  const { t } = useT();
  const [sopText, setSopText] = useState('');
  const [draft, setDraft] = useState<DraftFields | null>(null);
  const [drafting, setDrafting] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [fieldErrors, setFieldErrors] = useState<string[]>([]);
  const [discardConfirming, setDiscardConfirming] = useState(false);
  const [saved, setSaved] = useState(false);

  const api = (window as any).floatingAPI;

  const handleDraft = () => {
    if (!sopText.trim() || drafting) return;
    setDrafting(true);
    setError(null);
    setFieldErrors([]);
    api
      ?.draftSkill({ dev_id: DEV_ID, sop_text: sopText })
      .then((res: any) => {
        setDrafting(false);
        if (!res || res.error || typeof res.draft !== 'string') {
          setError(t('skDraftError'));
          return;
        }
        setDraft(parseDraftMarkdown(res.draft));
        setSaved(false);
      })
      .catch(() => {
        setDrafting(false);
        setError(t('skDraftError'));
      });
  };

  const updateDraftField = (key: keyof DraftFields, value: string) => {
    setDraft((prev) => (prev ? { ...prev, [key]: value } : prev));
  };

  const handleSave = () => {
    if (!draft || saving) return;
    setSaving(true);
    setError(null);
    setFieldErrors([]);
    api
      ?.saveSkill({
        dev_id: DEV_ID,
        name: draft.name,
        description: draft.description,
        markdown: buildSkillMarkdown(draft),
      })
      .then((res: any) => {
        setSaving(false);
        if (res && res.error) {
          if (res.status === 422 && Array.isArray(res.detail)) {
            setFieldErrors(res.detail);
          } else {
            setError(t('skSaveError'));
          }
          return;
        }
        setSaved(true);
      })
      .catch(() => {
        setSaving(false);
        setError(t('skSaveError'));
      });
  };

  const handleDiscardConfirm = () => {
    setDraft(null);
    setSopText('');
    setFieldErrors([]);
    setError(null);
    setSaved(false);
    setDiscardConfirming(false);
  };

  return (
    <div className="standalone-shell skill-review-panel" role="main">
      <div className="standalone-heading-row">
        <h1 className="standalone-heading">{draft ? t('skReviewTitle').replace('{name}', draft.name || t('skUntitled')) : t('skNoDrafts')}</h1>
        <span className="experimental-badge">{t('skExperimental')}</span>
      </div>

      {!draft && (
        <>
          <p className="standalone-body">
            {t('skIntro')}
          </p>

          <div className="field-group">
            <label className="field-label" htmlFor="sop-input">
              {t('skPasteSop')}
            </label>
            <textarea
              id="sop-input"
              className="free-text-input no-drag"
              placeholder={t('skSopPlaceholder')}
              value={sopText}
              onChange={(e) => setSopText(e.target.value)}
              rows={8}
            />
          </div>

          {error && (
            <div className="standalone-error" role="alert">
              {error}
            </div>
          )}

          <div className="standalone-actions">
            <button
              type="button"
              className="btn-submit"
              aria-label={t('skDraftBtn')}
              disabled={drafting || !sopText.trim()}
              onClick={handleDraft}
            >
              {drafting ? t('skDrafting') : t('skDraftBtn')}
            </button>
          </div>
        </>
      )}

      {draft && !discardConfirming && (
        <>
          <div className="field-group">
            <label className="field-label" htmlFor="skill-name">
              {t('skFieldName')}
            </label>
            <input
              id="skill-name"
              type="text"
              className="field-input no-drag"
              value={draft.name}
              onChange={(e) => updateDraftField('name', e.target.value)}
            />
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="skill-description">
              {t('skFieldDescription')}
            </label>
            <input
              id="skill-description"
              type="text"
              className="field-input no-drag"
              value={draft.description}
              onChange={(e) => updateDraftField('description', e.target.value)}
            />
          </div>

          {fieldErrors.length > 0 && (
            <div className="field-group">
              {fieldErrors.map((msg, i) => (
                <p key={i} className="field-error" role="alert">
                  {FIELD_ERROR_KEYS[msg] ? t(FIELD_ERROR_KEYS[msg]) : msg}
                </p>
              ))}
            </div>
          )}

          <div className="field-group">
            <label className="field-label" htmlFor="skill-when-to-use">
              {t('skFieldWhenToUse')}
            </label>
            <input
              id="skill-when-to-use"
              type="text"
              className="field-input no-drag"
              value={draft.whenToUse}
              onChange={(e) => updateDraftField('whenToUse', e.target.value)}
            />
          </div>

          <div className="field-group">
            <label className="field-label" htmlFor="skill-procedure">
              {t('skFieldProcedure')}
            </label>
            <textarea
              id="skill-procedure"
              className="free-text-input no-drag"
              value={draft.body}
              onChange={(e) => updateDraftField('body', e.target.value)}
              rows={10}
            />
          </div>

          {error && (
            <div className="standalone-error" role="alert">
              {error}
            </div>
          )}

          {saved && (
            <p className="standalone-body" role="status">
              {t('skSaved')}
            </p>
          )}

          <div className="standalone-actions">
            <button
              type="button"
              className="btn-secondary"
              aria-label={t('skDiscardBtn')}
              disabled={saving}
              onClick={() => setDiscardConfirming(true)}
            >
              {t('skDiscardBtn')}
            </button>
            <button
              type="button"
              className="btn-submit"
              aria-label={t('skSaveBtn')}
              disabled={saving || !draft.name.trim() || !draft.description.trim()}
              onClick={handleSave}
            >
              {t('skSaveBtn')}
            </button>
          </div>
        </>
      )}

      {draft && discardConfirming && (
        <div className="consent-list__confirm">
          <p className="standalone-body">{t('skDiscardConfirm')}</p>
          <div className="consent-list__confirm-actions">
            <button
              type="button"
              className="btn-secondary"
              aria-label={t('settingsCancel')}
              onClick={() => setDiscardConfirming(false)}
            >
              {t('settingsCancel')}
            </button>
            <button
              type="button"
              className="btn-destructive"
              aria-label={t('skConfirmDiscardAria')}
              onClick={handleDiscardConfirm}
            >
              {t('skDiscardBtn')}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

export default SkillReviewPanel;
