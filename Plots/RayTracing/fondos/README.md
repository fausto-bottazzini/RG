# Fondos de cielo

En [lensing.py](../lensing.py), elegí una clave en `FONDO` o pasala con `--fondo`. Para usar otro panorama equirectangular de 360° × 180°, pasá `--textura ruta` y su crédito con `--credito`.

| Clave | Archivo | Fuente |
| --- | --- | --- |
| `cielo` | [eso0932a.jpg](eso0932a.jpg) | [The Milky Way panorama](https://www.eso.org/public/images/eso0932a/), ESO/S. Brunier, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |
| `gaia` | [starmap_2020_4k.webp](starmap_2020_4k.webp) | [Deep Star Maps 2020](https://svs.gsfc.nasa.gov/4851/), NASA Scientific Visualization Studio / Ernie Wright (USRA). Mapa completo en coordenadas celestes. |
| `estrellas` | [hiptyc_2020_4k.webp](hiptyc_2020_4k.webp) | [Deep Star Maps 2020](https://svs.gsfc.nasa.gov/4851/), NASA Scientific Visualization Studio / Ernie Wright (USRA). Estrellas de Hipparcos y Tycho. |

Los dos mapas de NASA se convirtieron de OpenEXR lineal a WebP de 8 bits con gamma 2,2. Los renders de RG reproyectan los panoramas mediante geodésicas nulas. Conservá los créditos al publicar imágenes y videos.

`grilla_esferica` genera meridianos y paralelos y admite animación. `grilla` conserva el plano a distancia finita.
