(() => {
  function namedField(name) {
    return name ? document.querySelector(`[name="${CSS.escape(name)}"]`) : null;
  }

  function fieldValue(name) {
    const field = namedField(name);
    return field ? field.value.trim() : '';
  }

  function providerFor(select) {
    return select.dataset.provider || fieldValue(select.dataset.providerField || '');
  }

  function baseUrlFor(select, provider) {
    if (select.dataset.baseField) return fieldValue(select.dataset.baseField);
    if (provider === 'ollama') return fieldValue(select.dataset.ollamaBaseField || '');
    if (provider === 'api') return fieldValue(select.dataset.apiBaseField || '');
    return '';
  }

  function statusFor(select) {
    const field = select.closest('.field');
    return field ? field.querySelector('[data-model-status]') : null;
  }

  function renderOptions(select, models, current, placeholder) {
    select.innerHTML = '';
    select.appendChild(new Option(placeholder || 'Select a model', ''));
    models.forEach((model) => select.appendChild(new Option(model, model)));
    if (current && !models.includes(current)) {
      select.appendChild(new Option(`${current} (current)`, current));
    }
    select.value = current && [...select.options].some((option) => option.value === current) ? current : '';
  }

  function shouldAutoLoad(select) {
    const providerField = select.dataset.loadWhenProviderField;
    if (!providerField) return true;
    return fieldValue(providerField) === providerFor(select);
  }

  async function loadModelPicker(select) {
    const provider = providerFor(select);
    const status = statusFor(select);
    const current = select.value || select.dataset.current || '';

    if (!['ollama', 'api'].includes(provider)) {
      renderOptions(select, [], current, 'No model needed for this provider');
      if (status) status.textContent = '';
      return;
    }

    const params = new URLSearchParams({
      provider,
      base_url: baseUrlFor(select, provider),
      api_key_env: fieldValue(select.dataset.apiKeyEnvField || ''),
    });

    select.dataset.loadedOnce = '1';
    select.disabled = true;
    if (status) status.textContent = `Loading ${provider} models...`;
    try {
      const response = await fetch(`/api/models?${params.toString()}`);
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.error || 'Could not load model list');
      renderOptions(select, payload.models || [], current, 'Select a model');
      if (status) status.textContent = payload.models?.length ? `${payload.models.length} models loaded` : 'No models returned by provider';
    } catch (error) {
      renderOptions(select, [], current, current ? 'Could not refresh models' : 'Could not load models');
      if (status) status.textContent = error.message;
    } finally {
      select.disabled = false;
    }
  }

  function initModelPickers(root = document) {
    const selects = [...root.querySelectorAll('[data-model-select]')];
    selects.forEach((select) => {
      const field = select.closest('.field');
      const refresh = field ? field.querySelector('[data-refresh-models]') : null;
      if (refresh) refresh.addEventListener('click', () => loadModelPicker(select));

      [
        select.dataset.providerField,
        select.dataset.baseField,
        select.dataset.ollamaBaseField,
        select.dataset.apiBaseField,
        select.dataset.apiKeyEnvField,
        select.dataset.loadWhenProviderField,
      ]
        .filter(Boolean)
        .forEach((name) => {
          const dependency = namedField(name);
          if (dependency) {
            dependency.addEventListener('change', () => {
              select.dataset.loadedOnce = '';
              if (shouldAutoLoad(select)) loadModelPicker(select);
            });
          }
        });

      if (shouldAutoLoad(select)) loadModelPicker(select);
    });
  }

  window.initModelPickers = initModelPickers;
  window.loadModelPicker = loadModelPicker;
})();
