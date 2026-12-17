// Fetch the speech models into models/ and check them. Usage: npm run models
// Files already there with the right checksum are kept.

import { createHash } from 'node:crypto';
import { createReadStream, createWriteStream } from 'node:fs';
import { mkdir, rename, rm } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { fileURLToPath } from 'node:url';

const MODELS_DIR = join(dirname(fileURLToPath(import.meta.url)), '..', 'models');
const KANARIA = 'https://huggingface.co/Parakeet-Inc/kanaria/resolve/3aa46a13011f357e7acb029e1ab0b4fa0986036a';
const CAMPPLUS = '3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx';

const FILES = [
    ['kanaria-v1.0/encoder.q8.onnx', `${KANARIA}/onnx/v1_0/encoder.q8.onnx`, '462b7554baad4a64ec9272cfe5126904c296c5be7e6ca6ada9aa4709d33af115'],
    ['kanaria-v1.0/decoder.onnx', `${KANARIA}/onnx/v1_0/decoder.onnx`, 'c707b1ec5a984187731492ffe7fdcf71d07c3100d00994df95407dd0814b456b'],
    ['kanaria-v1.0/joiner.onnx', `${KANARIA}/onnx/v1_0/joiner.onnx`, 'd5adbd7cc44de800307c89b55dfc3f6aa7888b071c553e367618c563d5f9071e'],
    ['kanaria-v1.0/tokens.txt', `${KANARIA}/onnx/v1_0/tokens.txt`, '591d1ef10411dda0bda1d01c3d7f17d3e6b9bdf4127b617186fae724fd1ba254'],
    ['kanaria-v1.0/LICENSE', `${KANARIA}/LICENSE`, 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'],
    ['kanaria-v1.0/NOTICE', `${KANARIA}/NOTICE`, '7cc517cdcf1111fc41f490cf5ef53b88ad991cedbb9b5d5f899c7901a43943ef'],
    ['silero_vad_v5.onnx', 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx', '6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396'],
    // Pinned: the file was re-uploaded with other content in 2026-11; the
    // speaker thresholds were measured on this one.
    [CAMPPLUS, `https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/0743f301363dec56491a490f6d6cbc9d67f9a3bf/${CAMPPLUS}`, 'aa3cfc16963a10586a9393f5035d6d6b57e98d358b347f80c2a30bf4f00ceba2'],
];

async function sha256(path) {
    const hash = createHash('sha256');
    await pipeline(createReadStream(path), hash);
    return hash.digest('hex');
}

async function fetchModel([name, url, expected]) {
    const path = join(MODELS_DIR, name);
    const current = await sha256(path).catch((err) => {
        if (err.code === 'ENOENT') return null;
        throw err;
    });
    if (current === expected) return console.log(`ok        ${name}`);

    console.log(`download  ${name}`);
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
    await mkdir(dirname(path), { recursive: true });
    const partial = `${path}.part`;
    await pipeline(Readable.fromWeb(response.body), createWriteStream(partial));
    if (await sha256(partial) !== expected) {
        await rm(partial);
        throw new Error(`${name}: checksum mismatch, download discarded`);
    }
    await rename(partial, path);
}

for (const file of FILES) await fetchModel(file);
console.log('All models are in place.');
