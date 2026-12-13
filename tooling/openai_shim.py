"""Routes the repo's Gemini-style calls (google.genai types.Part lists + GenerateContentConfig dicts)
to the OpenAI Responses API when the model name is an OpenAI model. Added for this project."""
import base64, time
from utils.openai_utils import get_openai_client

def is_openai(model_name):
    m = (model_name or '').lower()
    return m.startswith(('gpt', 'o1', 'o3', 'o4'))

def _parts_to_input(contents):
    items = []
    seq = contents if isinstance(contents, (list, tuple)) else [contents]
    for p in seq:
        if isinstance(p, str):
            items.append({'type': 'input_text', 'text': p}); continue
        parts = getattr(p, 'parts', None)
        sub = parts if parts else [p]
        for q in sub:
            txt = getattr(q, 'text', None)
            blob = getattr(q, 'inline_data', None)
            if txt:
                items.append({'type': 'input_text', 'text': txt})
            elif blob is not None and blob.data is not None:
                b64 = base64.b64encode(blob.data).decode()
                mt = blob.mime_type or 'application/octet-stream'
                if mt.startswith('image/'):
                    items.append({'type': 'input_image', 'image_url': f'data:{mt};base64,{b64}'})
                else:
                    items.append({'type': 'input_file', 'filename': 'document.pdf', 'file_data': f'data:{mt};base64,{b64}'})
    return [{'role': 'user', 'content': items}]

def _sys_text(si):
    if si is None: return None
    if isinstance(si, str): return si
    try: return '\n'.join(getattr(x, 'text', str(x)) for x in (si if isinstance(si, list) else [si]))
    except Exception: return str(si)

def call_openai_responses(contents, model_name, generation_configs=None, result_parsing_func=None,
                          check_parsed_response_not_none=True, max_retries=5, base_interval_sec=5):
    cfg = dict(generation_configs or {})
    kw = {}
    instr = _sys_text(cfg.get('system_instruction'))
    if instr: kw['instructions'] = instr
    tools = cfg.get('tools') or []
    if any('google_search' in str(t).lower() or 'googlesearch' in str(t).lower() for t in tools):
        kw['tools'] = [{'type': 'web_search'}]
    import os as _os; kw['reasoning'] = {'effort': _os.environ.get('PO_REASONING', 'low')}
    client = get_openai_client(); raw = parsed = None
    for attempt in range(max_retries):
        try:
            r = client.responses.create(model=model_name, input=_parts_to_input(contents), **kw)
            raw = r.output_text
            if not raw: raise ValueError('empty response')
            parsed = result_parsing_func(raw) if result_parsing_func else raw
            if check_parsed_response_not_none:
                assert parsed is not None, f'Parsed response is None. Raw:\n{raw[:2000]}'
            return {'raw_response': raw, 'parsed_response': parsed}
        except Exception as e:
            print(f'Warning: OpenAI Responses call ({model_name}) failed attempt {attempt+1}/{max_retries}: {e}')
            if attempt + 1 == max_retries: raise
            time.sleep(base_interval_sec * (2 ** attempt))
    return {'raw_response': raw, 'parsed_response': parsed}
