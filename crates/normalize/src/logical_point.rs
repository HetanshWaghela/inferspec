use super::{LogicalPoint, NormalizeError, ObservationFamily};

pub(super) fn parse_logical_point(
    point: &str,
    layer_count: u32,
) -> Result<LogicalPoint, NormalizeError> {
    let global = match point {
        "embedding_out" => Some(ObservationFamily::EmbeddingOutput),
        "final_norm_out" => Some(ObservationFamily::FinalNormOutput),
        "logits" => Some(ObservationFamily::FinalLogits),
        "filtered_logits" => Some(ObservationFamily::FilteredLogits),
        _ => None,
    };
    if let Some(family) = global {
        return Ok(LogicalPoint {
            family,
            layer: None,
        });
    }
    let rest = point
        .strip_prefix("block[")
        .ok_or(NormalizeError::LogicalPoint)?;
    let (encoded_layer, suffix) = rest.split_once("].").ok_or(NormalizeError::LogicalPoint)?;
    if encoded_layer.is_empty()
        || (encoded_layer.len() > 1 && encoded_layer.starts_with('0'))
        || !encoded_layer.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(NormalizeError::LogicalPoint);
    }
    let layer = encoded_layer
        .parse::<u32>()
        .map_err(|_| NormalizeError::LogicalPoint)?;
    if layer >= layer_count {
        return Err(NormalizeError::LogicalPoint);
    }
    let family = match suffix {
        "attention_norm_out" => ObservationFamily::AttentionNormOutput,
        "q_post_rope" => ObservationFamily::AttentionQuery,
        "k_post_rope" => ObservationFamily::AttentionKey,
        "v" => ObservationFamily::AttentionValue,
        "attention_scores" => ObservationFamily::AttentionScores,
        "attention_probabilities" => ObservationFamily::AttentionProbabilities,
        "attn_out" => ObservationFamily::AttentionOutput,
        "post_attention_residual" => ObservationFamily::PostAttentionResidual,
        "ffn_norm_out" => ObservationFamily::FfnNormOutput,
        "mlp_gate" => ObservationFamily::MlpGate,
        "mlp_up" => ObservationFamily::MlpUp,
        "mlp_product" => ObservationFamily::MlpProduct,
        "mlp_out" => ObservationFamily::MlpOutput,
        "resid_out" => ObservationFamily::ResidualOutput,
        _ => return Err(NormalizeError::LogicalPoint),
    };
    Ok(LogicalPoint {
        family,
        layer: Some(layer),
    })
}
