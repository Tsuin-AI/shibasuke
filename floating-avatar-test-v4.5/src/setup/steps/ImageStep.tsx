// src/setup/steps/ImageStep.tsx — screen 4
//
// Replaces the reference flow's "customize your character" wardrobe: instead
// of picking a sprite, you give the twin your own face.
import React, { useRef, useState } from 'react';
import { StringKey } from '../../i18n';

interface Props {
  dataUrl: string | null;
  fallback: string;
  onSaved: (dataUrl: string) => void;
  // Optional second frame (mouth open) for lip-sync. Absent = single static
  // avatar with the CSS speaking rings only.
  openDataUrl?: string | null;
  onOpenSaved?: (dataUrl: string | null) => void;
  // Lip-sync on/off. The parent stops passing onOpenSaved when this is off, which
  // collapses the step to a single (resting-frame) uploader.
  lipSync: boolean;
  onLipSyncChange: (v: boolean) => void;
  // Bundled default open frame, previewed when no custom open frame is uploaded.
  openFallback?: string;
  t: (key: StringKey) => string;
}

const MAX_BYTES = 10 * 1024 * 1024;
// The avatar renders at ~236px in the floating shell. 512 covers retina with
// room to spare — and stops an 8MB phone photo becoming a permanent asset.
// (The bundled fallback JPG is 1.4MB for that same 236px slot.)
const MAX_EDGE = 512;

// Centre-crop to a square, then downscale. Square because every surface that
// shows the avatar is 1:1, and cropping here beats CSS object-fit stretching
// an oversized bitmap on every render.
function downscaleToSquare(file: File): Promise<{ blob: Blob; ext: string }> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      const side = Math.min(img.naturalWidth, img.naturalHeight);
      const edge = Math.min(side, MAX_EDGE);
      const canvas = document.createElement('canvas');
      canvas.width = edge;
      canvas.height = edge;
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        reject(new Error('Canvas unavailable'));
        return;
      }
      ctx.drawImage(
        img,
        (img.naturalWidth - side) / 2,
        (img.naturalHeight - side) / 2,
        side,
        side,
        0,
        0,
        edge,
        edge
      );
      canvas.toBlob(
        (blob) => (blob ? resolve({ blob, ext: 'png' }) : reject(new Error('Encode failed'))),
        'image/png'
      );
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('That file could not be read as an image.'));
    };
    img.src = url;
  });
}

const ImageStep: React.FC<Props> = ({
  dataUrl,
  fallback,
  onSaved,
  openDataUrl,
  onOpenSaved,
  lipSync,
  onLipSyncChange,
  openFallback,
  t,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const openInputRef = useRef<HTMLInputElement | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // Shared by the resting-frame and the optional talking-frame pickers: both
  // go through the SAME centre-crop + 512px downscale, so the two frames share
  // one crop origin and the mouth swap can't make the face jump.
  const pick = async (
    e: React.ChangeEvent<HTMLInputElement>,
    save: (buffer: ArrayBuffer, ext: string) => Promise<any>,
    done: (dataUrl: string) => void
  ) => {
    const file = e.target.files && e.target.files[0];
    // Reset so re-picking the same file still fires onChange.
    e.target.value = '';
    if (!file) return;

    if (file.size > MAX_BYTES) {
      setError('That image is over 10 MB. Try a smaller one.');
      return;
    }
    setError(null);
    setBusy(true);
    try {
      const { blob, ext } = await downscaleToSquare(file);
      const buffer = await blob.arrayBuffer();
      const res = await save(buffer, ext);
      if (res && res.error) throw new Error(res.message || 'Could not save the image.');
      done(res.dataUrl);
    } catch (err: any) {
      setError(err.message || 'Could not use that image.');
    } finally {
      setBusy(false);
    }
  };

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) =>
    pick(e, (buf, ext) => (window as any).floatingAPI.saveAvatarImage(buf, ext), onSaved);

  const handleOpenFile = (e: React.ChangeEvent<HTMLInputElement>) =>
    pick(
      e,
      (buf, ext) => (window as any).floatingAPI.saveAvatarOpenImage(buf, ext),
      (url) => onOpenSaved && onOpenSaved(url)
    );

  const removeOpen = async () => {
    try {
      await (window as any).floatingAPI.clearAvatarOpenImage?.();
      onOpenSaved && onOpenSaved(null);
    } catch (err: any) {
      setError(err.message || 'Could not remove the image.');
    }
  };

  return (
    <>
      <div className="setup-step__head">
        <h1 className="setup-step__title">{t('imageTitle')}</h1>
        <p className="setup-step__help">{t('imageHelp')}</p>
      </div>

      <div className="setup-avatar-preview">
        <img src={dataUrl || fallback} alt="" className="setup-avatar-preview__img" />
      </div>

      {error && <p className="setup-error" role="alert">{error}</p>}

      <label className="setup-step__help switch-row">
        <span className="switch">
          <input
            type="checkbox"
            checked={lipSync}
            onChange={(e) => onLipSyncChange(e.target.checked)}
          />
          <span className="switch__track" aria-hidden="true" />
          <span className="switch__thumb" aria-hidden="true" />
        </span>
        <span>{t('lipSyncLabel')}</span>
      </label>

      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        onChange={handleFile}
        className="sr-only"
        aria-hidden="true"
        tabIndex={-1}
      />
      <button
        type="button"
        className="btn-secondary setup-wide-btn"
        disabled={busy}
        onClick={() => inputRef.current?.click()}
      >
        {busy ? '…' : t(dataUrl ? 'changeImage' : 'chooseImage')}
      </button>

      {/* OPTIONAL second frame. Single image stays the default path; this only
          matters if you want the mouth to move while the twin speaks. */}
      {onOpenSaved && (
        <div className="setup-open-frame">
          <p className="setup-step__help">{t('openImageHelp')}</p>
          {(openDataUrl || openFallback) && (
            <div className="setup-avatar-preview">
              <img src={openDataUrl || openFallback} alt="" className="setup-avatar-preview__img" />
            </div>
          )}
          <input
            ref={openInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={handleOpenFile}
            className="sr-only"
            aria-hidden="true"
            tabIndex={-1}
          />
          <button
            type="button"
            className="btn-secondary setup-wide-btn"
            disabled={busy}
            onClick={() => openInputRef.current?.click()}
          >
            {busy ? '…' : t(openDataUrl ? 'changeOpenImage' : 'chooseOpenImage')}
          </button>
          {openDataUrl && (
            <button type="button" className="setup-skip" disabled={busy} onClick={removeOpen}>
              {t('removeOpenImage')}
            </button>
          )}
        </div>
      )}
    </>
  );
};

export default ImageStep;
