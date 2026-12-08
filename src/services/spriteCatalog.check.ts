import assert from 'node:assert/strict';
import {
  configureSpriteRuntime,
  resolveKurisuSprite,
  type CustomSpriteManifest,
} from './spriteCatalog.ts';

// 1. Default static Kurisu resolution
configureSpriteRuntime({
  backendBaseUrl: '',
  activePackId: 'kurisu',
  revision: 1,
  customManifest: null,
});
assert.equal(
  resolveKurisuSprite('neutral', 'closed', false, 'default', 'closeup'),
  '/assets/sprites/kurisu/CRS_JLD_40000100.png'
);
assert.equal(
  resolveKurisuSprite('happy', 'open', false, 'crossed_arms', 'medium'),
  '/assets/sprites/kurisu/CRS_JME_40000302.png'
);
assert.equal(
  resolveKurisuSprite('neutral', 'closed', false, 'backview', 'full'),
  '/assets/sprites/kurisu/CRS_JSF_00000001.png'
);

// 2. Backend dynamic URL with hot-reload revision query
configureSpriteRuntime({
  backendBaseUrl: 'http://127.0.0.1:8000/',
  activePackId: 'kurisu',
  revision: 7,
  customManifest: null,
});
assert.equal(
  resolveKurisuSprite('blushing', 'half', false, 'default', 'closeup'),
  'http://127.0.0.1:8000/api/assets/sprites/kurisu/CRS_JLD_40000801.png?v=7'
);

// 3. Hologram pack returns empty string (no 404 fetch)
configureSpriteRuntime({ activePackId: 'hologram' });
assert.equal(resolveKurisuSprite('neutral', 'closed', false, 'default', 'closeup'), '');

// 4. Custom Avatar Pack with emotion + mouth + blink fallbacks
const manifest: CustomSpriteManifest = {
  id: 'my-oc',
  name: 'My OC',
  default_sprite: 'neutral_closed.png',
  emotions: {
    neutral: { closed: 'neutral_closed.png', open: 'neutral_open.png' },
    happy: { closed: 'happy_closed.png', blink: 'happy_blink.png' },
  },
};
configureSpriteRuntime({
  backendBaseUrl: 'http://127.0.0.1:8000',
  activePackId: 'my-oc',
  revision: 3,
  customManifest: manifest,
});
// half falls back to open when half is omitted
assert.equal(
  resolveKurisuSprite('neutral', 'half', false),
  'http://127.0.0.1:8000/api/assets/sprites/my-oc/neutral_open.png?v=3'
);
// unmapped emotion falls back to neutral
assert.equal(
  resolveKurisuSprite('surprised', 'closed', false),
  'http://127.0.0.1:8000/api/assets/sprites/my-oc/neutral_closed.png?v=3'
);
// blink uses explicit blink sprite when available
assert.equal(
  resolveKurisuSprite('happy', 'closed', true),
  'http://127.0.0.1:8000/api/assets/sprites/my-oc/happy_blink.png?v=3'
);

console.log('spriteCatalog checks passed.');
