"""Add the Ling decode cache at the existing vLLM modular expert call site."""
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_text()
target = '        self.g1_scale_c = layer.g1_scale_c\n'
assert source.count(target) == 1
source = source.replace(target, target + '''        self.ling_name = layer.layer_name
''')
target = '        # Per-token: input is unquantized, quantize it here.'
assert source.count(target) == 1
source = source.replace(target, '''        if global_num_experts == 512 and self.per_token_activation:
            import ling_cache
            return ling_cache.forward(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                                      activation, global_num_experts, a1q_scale, self._ling_original)
        return self._ling_original(output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                                   global_num_experts, a1q_scale)

    def _ling_original(self, output, hidden_states, w1, w2, topk_weights, topk_ids, activation,
                       global_num_experts, a1q_scale, slots=None):
        import flashinfer
''' + target)
for a,b in {'self.quant_config.w1_scale.view':'(slots.s1 if slots else self.quant_config.w1_scale).view',
            'self.quant_config.w2_scale.view':'(slots.s2 if slots else self.quant_config.w2_scale).view',
            'output1_scale_scalar=self.g1_scale_c,':'output1_scale_scalar=slots.g1 if slots else self.g1_scale_c,',
            'output1_scale_gate_scalar=output1_scale_gate_scalar,':'output1_scale_gate_scalar=slots.ga if slots else output1_scale_gate_scalar,',
            'output2_scale_scalar=self.quant_config.g2_alphas,':'output2_scale_scalar=slots.g2 if slots else self.quant_config.g2_alphas,',
            'local_num_experts=self.local_num_experts,':'local_num_experts=slots.n if slots else self.local_num_experts,'}.items():
    before, after = source.split('class TrtLlmNvFp4ExpertsMonolithic')
    assert before.count(a)==1, a
    source=before.replace(a,b)+'class TrtLlmNvFp4ExpertsMonolithic'+after
Path(sys.argv[2]).write_text(source)
