# Contribuciones

¡Gracias por tu interés en contribuir a sf3_agent!

## Flujo básico
1. Crea un issue describiendo el cambio.
2. Abre un PR referenciando el issue.
3. Asegúrate de que los tests y linters pasen.
4. **Firma tus commits** usando DCO (Developer Certificate of Origin).

## DCO (obligatorio)
Incluye en cada commit una línea de firma:


Al firmar declaras que tienes derecho a contribuir el código bajo la licencia del proyecto
(AGPL-3.0-or-later). Ver archivo `DCO` para el texto completo.

## Estilo y licencias
- Añade en cada archivo fuente: `SPDX-License-Identifier: AGPL-3.0-or-later`
- No introduzcas dependencias con copyleft fuerte dentro del proceso (p. ej. `import ultralytics`).
- Cualquier integración con detectores de terceros debe hacerse **por proceso externo** (CLI/HTTP).

