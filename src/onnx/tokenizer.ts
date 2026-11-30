import { Tokenizer } from '@huggingface/tokenizers';

export interface Encoding {
  ids: number[];
  tokens: string[];
  attentionMask: number[];
  /** Segment of each token: 0 for sentence A (incl. `[CLS]` and its `[SEP]`), 1 for sentence B. */
  tokenTypeIds: number[];
  /** Index of the first sentence-B token, or `undefined` for a single sentence. */
  sentenceBStart?: number;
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

/** Encodes one sentence, or a pair as BERT expects: `[CLS] A [SEP] B [SEP]`. */
export function encode(tokenizer: Tokenizer, text: string, textB?: string): Encoding {
  const { ids, tokens, attention_mask, token_type_ids } = tokenizer.encode(text, {
    text_pair: textB || null,
    return_token_type_ids: true,
  });
  const start = token_type_ids.indexOf(1);
  return {
    ids,
    tokens,
    attentionMask: attention_mask,
    tokenTypeIds: token_type_ids,
    ...(textB && start > 0 && { sentenceBStart: start }),
  };
}
