use std::ffi::{c_char, c_void};
use std::panic::{catch_unwind, UnwindSafe};
use std::slice;
use std::str;
use std::sync::OnceLock;

use tokenizers::decoders;
use tokenizers::models::wordpiece::WordPiece;
use tokenizers::normalizers::bert::BertNormalizer;
use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
use tokenizers::processors::bert::BertProcessing;
use tokenizers::{AddedToken, PostProcessor, Tokenizer, TruncationParams};

type MarchValue = i64;

// These declarations mirror the relevant functions in runtime/march_ffi.h.
#[repr(C)]
struct MarchSlice {
    ptr: *const u8,
    len: usize,
}

extern "C" {
    fn march_str_borrow(value: MarchValue) -> MarchSlice;
    fn march_str_new(ptr: *const u8, len: usize) -> MarchValue;
    fn march_ok(value: MarchValue) -> MarchValue;
    fn march_err(value: MarchValue) -> MarchValue;
    fn march_resource_type(name: *const c_char, drop: extern "C" fn(*mut c_void)) -> i32;
    fn march_resource_new(type_id: i32, ptr: *mut c_void) -> MarchValue;
    fn march_resource_get(value: MarchValue, type_id: i32) -> *mut c_void;
}

fn tokenizer_type_id() -> i32 {
    static TYPE_ID: OnceLock<i32> = OnceLock::new();
    *TYPE_ID.get_or_init(|| unsafe {
        march_resource_type(c"march_ml.HfTokenizer.Tokenizer".as_ptr(), drop_tokenizer)
    })
}

extern "C" fn drop_tokenizer(ptr: *mut c_void) {
    // march_resource_new takes exclusive ownership of this boxed tokenizer.
    unsafe { drop(Box::from_raw(ptr.cast::<Tokenizer>())) };
}

fn with_march_str<T>(
    value: MarchValue,
    f: impl FnOnce(&str) -> Result<T, String>,
) -> Result<T, String> {
    let MarchSlice { ptr, len } = unsafe { march_str_borrow(value) };
    let bytes = if len == 0 {
        &[]
    } else {
        // The borrowed slice is valid for the duration of this extern call.
        unsafe { slice::from_raw_parts(ptr, len) }
    };
    let text = str::from_utf8(bytes).map_err(|_| "tokenizer expects UTF-8".to_owned())?;
    f(text)
}

fn march_string(value: &str) -> MarchValue {
    unsafe { march_str_new(value.as_ptr(), value.len()) }
}

fn with_result(f: impl FnOnce() -> Result<MarchValue, String> + UnwindSafe) -> MarchValue {
    match catch_unwind(f) {
        Ok(Ok(value)) => unsafe { march_ok(value) },
        Ok(Err(message)) => unsafe { march_err(march_string(&message)) },
        Err(_) => unsafe { march_err(march_string("unexpected Hugging Face tokenizer panic")) },
    }
}

fn load_json_tokenizer(data: &str) -> Result<Tokenizer, String> {
    Tokenizer::from_bytes(data).map_err(|err| format!("invalid tokenizer: {err}"))
}

fn load_bert_vocab(data: &str) -> Result<Tokenizer, String> {
    let vocab =
        WordPiece::read_bytes(data.as_bytes()).map_err(|err| format!("read BERT vocab: {err}"))?;
    let required_id = |token| {
        vocab
            .get(token)
            .copied()
            .ok_or_else(|| format!("BERT vocab is missing {token}"))
    };
    required_id("[UNK]")?;
    let cls = ("[CLS]".to_owned(), required_id("[CLS]")?);
    let sep = ("[SEP]".to_owned(), required_id("[SEP]")?);
    let special_tokens = ["[UNK]", "[SEP]", "[CLS]", "[PAD]", "[MASK]"]
        .into_iter()
        .filter(|token| vocab.contains_key(*token))
        .map(|token| AddedToken::from(token, true))
        .collect::<Vec<_>>();

    let model = WordPiece::builder()
        .vocab(vocab)
        .build()
        .map_err(|err| format!("build BERT WordPiece model: {err}"))?;
    let mut tokenizer = Tokenizer::new(model);
    tokenizer
        .with_normalizer(Some(BertNormalizer::default()))
        .with_pre_tokenizer(Some(BertPreTokenizer))
        .with_post_processor(Some(BertProcessing::new(sep, cls)))
        .with_decoder(Some(decoders::wordpiece::WordPiece::default()));
    tokenizer.add_special_tokens(&special_tokens);
    Ok(tokenizer)
}

fn configure_tokenizer(
    mut tokenizer: Tokenizer,
    max_tokens: Option<usize>,
) -> Result<Tokenizer, String> {
    if let Some(max_tokens) = max_tokens {
        if tokenizer
            .get_post_processor()
            .is_some_and(|processor| processor.added_tokens(false) > max_tokens)
        {
            return Err("tokenizer has too many special tokens".to_owned());
        }
    }
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(max_tokens.map(|max_length| TruncationParams {
            max_length,
            ..TruncationParams::default()
        }))
        .map_err(|err| format!("configure tokenizer: {err}"))?;
    Ok(tokenizer)
}

fn load_resource(
    data: MarchValue,
    max_tokens: Option<i64>,
    load: fn(&str) -> Result<Tokenizer, String>,
) -> MarchValue {
    with_result(|| {
        let max_tokens = match max_tokens {
            Some(max_tokens) => Some(
                usize::try_from(max_tokens)
                    .ok()
                    .filter(|&max_tokens| max_tokens > 0)
                    .ok_or_else(|| "tokenizer length must be positive".to_owned())?,
            ),
            None => None,
        };
        let tokenizer = configure_tokenizer(with_march_str(data, load)?, max_tokens)?;
        let type_id = tokenizer_type_id();
        let ptr = Box::into_raw(Box::new(tokenizer)).cast();
        Ok(unsafe { march_resource_new(type_id, ptr) })
    })
}

#[no_mangle]
extern "C" fn march_ml_tokenizer_load(data: MarchValue, max_tokens: i64) -> MarchValue {
    load_resource(data, Some(max_tokens), load_json_tokenizer)
}

#[no_mangle]
extern "C" fn march_ml_tokenizer_load_bert_vocab(data: MarchValue, max_tokens: i64) -> MarchValue {
    load_resource(data, Some(max_tokens), load_bert_vocab)
}

#[no_mangle]
extern "C" fn march_ml_tokenizer_load_raw(data: MarchValue) -> MarchValue {
    load_resource(data, None, load_json_tokenizer)
}

fn with_tokenizer_text(
    handle: MarchValue,
    text: MarchValue,
    f: impl FnOnce(&Tokenizer, &str) -> Result<String, String> + UnwindSafe,
) -> MarchValue {
    with_result(|| {
        let ptr = unsafe { march_resource_get(handle, tokenizer_type_id()) };
        // The March caller retains the resource throughout this call.
        let tokenizer = unsafe { &*ptr.cast::<Tokenizer>() };
        with_march_str(text, |text| f(tokenizer, text)).map(|output| march_string(&output))
    })
}

fn join_ids(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
}

fn encode(handle: MarchValue, text: MarchValue, add_special_tokens: bool) -> MarchValue {
    with_tokenizer_text(handle, text, |tokenizer, text| {
        let encoding = tokenizer
            .encode(text, add_special_tokens)
            .map_err(|err| format!("encode text: {err}"))?;
        Ok(join_ids(encoding.get_ids()))
    })
}

#[no_mangle]
extern "C" fn march_ml_tokenizer_encode(handle: MarchValue, text: MarchValue) -> MarchValue {
    encode(handle, text, true)
}

#[no_mangle]
extern "C" fn march_ml_tokenizer_encode_pair(
    handle: MarchValue,
    first: MarchValue,
    second: MarchValue,
) -> MarchValue {
    with_tokenizer_text(handle, first, |tokenizer, first| {
        if let (Some(truncation), Some(processor)) =
            (tokenizer.get_truncation(), tokenizer.get_post_processor())
        {
            if processor.added_tokens(true) > truncation.max_length {
                return Err("tokenizer pair limit is too small for its special tokens".to_owned());
            }
        }

        let encoding = with_march_str(second, |second| {
            tokenizer
                .encode((first, second), true)
                .map_err(|err| format!("encode text pair: {err}"))
        })?;
        Ok(format!(
            "{}|{}",
            join_ids(encoding.get_ids()),
            join_ids(encoding.get_type_ids())
        ))
    })
}

#[no_mangle]
extern "C" fn march_ml_tokenizer_encode_raw(handle: MarchValue, text: MarchValue) -> MarchValue {
    encode(handle, text, false)
}

#[no_mangle]
extern "C" fn march_ml_tokenizer_decode(handle: MarchValue, ids: MarchValue) -> MarchValue {
    with_tokenizer_text(handle, ids, |tokenizer, ids| {
        let ids = ids
            .split_terminator(',')
            .map(|id| {
                id.parse::<u32>()
                    .map_err(|err| format!("invalid token ID {id:?}: {err}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        tokenizer
            .decode(&ids, true)
            .map_err(|err| format!("decode tokens: {err}"))
    })
}
