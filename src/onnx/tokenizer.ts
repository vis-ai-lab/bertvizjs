import { Tokenizer } from '@huggingface/tokenizers';

export interface Encoding {
  ids: number[];
  tokens: string[];
  attentionMask: number[];
}

/**
 * Downloads `tokenizer.json` + `tokenizer_config.json` from `baseUrl`, either a
 * local export directory or a Hub `resolve/main/` URL (see `resolveModelSource`).
 */
export async function loadTokenizer(baseUrl: string): Promise<Tokenizer> {
  const fetchJson = async (file: string) => {
    const res = await fetch(`${baseUrl}${file}`);
    if (!res.ok) throw new Error(`Failed to fetch ${baseUrl}${file}: ${res.status}`);
    return res.json();
  };
  const [tokenizerJson, tokenizerConfig] = await Promise.all([
    fetchJson('tokenizer.json'),
    fetchJson('tokenizer_config.json'),
  ]);
  return new Tokenizer(tokenizerJson, tokenizerConfig);
}

export function encode(tokenizer: Tokenizer, text: string): Encoding {
  const { ids, tokens, attention_mask } = tokenizer.encode(text);
  return { ids, tokens, attentionMask: attention_mask };
}
