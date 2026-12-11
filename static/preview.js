const input = document.querySelector('#image');
const preview = document.querySelector('#local-preview');
let previewUrl;
input?.addEventListener('change', () => {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  const file = input.files?.[0];
  preview.hidden = !file;
  if (file) {
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.alt = `Preview of ${file.name}`;
  } else {
    preview.removeAttribute('src');
  }
});
