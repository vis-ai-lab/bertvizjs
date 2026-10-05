import { Tokenizer } from '@huggingface/tokenizers';

const HUB = 'https://huggingface.co';

export interface Encoding {
  ids: number[];
  tokens: string[];
  attentionMask: number[];
}

/** Downloads `tokenizer.json` + `tokenizer_config.json` from the Hub. */
export async function loadTokenizer(repo: string): Promise<Tokenizer> {
  const fetchJson = async (file: string) => {
    const res = await fetch(`${HUB}/${repo}/resolve/main/${file}`);
    if (!res.ok) throw new Error(`Failed to fetch ${repo}/${file}: ${res.status}`);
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
