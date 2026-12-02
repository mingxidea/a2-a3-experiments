"""Render the declared per-image and per-style settings using route 4's native sampler."""
from argparse import Namespace
import json
import os
from pathlib import Path

import route4


def main():
    inputs = Path('input')
    recipes = json.loads(Path('recipes.json').read_bytes())
    args = Namespace(input=inputs, out=Path('out/full24_adaptive'), sources=None, styles=None,
                     native_cfg=False, pilot=False, controls='none', resume=True, seed=42)
    content, bank = route4.load_inputs(args)
    if set(recipes) != set(content) or any(set(row) != set(bank) for row in recipes.values()):
        raise ValueError('Recipe coverage differs from input grid')
    from style_condition.kodak24_receive import read_styles
    descriptions = read_styles(inputs/'style_prompts.json')
    prompts = {(key, style): descriptions[style]+' '+src['caption']
               for key,(src, _) in content.items() for style in bank}
    runtime = Namespace(model=Path(os.getenv('VAA_MODEL', route4.CLOUD/'vaa-r5/models/Qwen-Image')),
                        upstream=Path(os.getenv('VAA_UPSTREAM', route4.CLOUD/'vaa-r5/src/upstream')),
                        vaa=Path(os.getenv('VAA_RUNTIME', route4.CLOUD/'omni22-cfg-trial-20261120/runtime')))
    identity = route4.native.gpu_identity(runtime)
    torch = route4.native.codec.torch
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    backend = route4.native.AnchorQwen(runtime)
    embed = backend.embed(sorted({'', *prompts.values()}))
    with torch.inference_mode():
        content_factors = route4.extract_factors(backend, {key: item[1] for key,item in content.items()})
        style_factors = route4.extract_factors(backend, bank)
        backend.vae.to('cuda')
        for key, item in content.items():
            src = item[0]
            width, height = (576,384) if src['width'] > src['height'] else (384,576)
            for style, packet in bank.items():
                recipe = recipes[key][style]
                config = Namespace(**vars(args), width=width, height=height, sigma=recipe['sigma'],
                                   cfg=recipe['cfg'], steps=recipe['steps'], style_gain=recipe['style_gain'],
                                   content_gain=recipe['content_gain'])
                route4.generate(config, {key:item}, {style:packet}, content_factors, style_factors,
                                backend, embed, prompts, identity, replay_record=None)


if __name__ == '__main__':
    main()
