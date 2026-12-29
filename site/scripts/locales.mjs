// The languages of the site besides English. Each one is a repository of the organization that holds a
// translation (docs/guide/tour.md, docs/guide/use-cases.md and docs/README.md, the home page of the language).
//
// The repositories are read from a folder: `TELVAX_TRANSLATIONS`, or `site/.translations/` (the site workflow
// checks them out there). A language whose folder is missing is left out, so a build without them is the
// English site.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const site = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

/**
 * `code` is the folder on the site (`/pt-br/`), `lang` the BCP 47 tag that Starlight uses for its own texts,
 * `repo` the repository (`url` is its address on GitHub). `sidebar` has the labels of the sidebar, by the key used in `astro.config.mjs`.
 */
export const LOCALES = [
  {
    code: 'pt-br',
    lang: 'pt-BR',
    label: 'Português (Brasil)',
    repo: 'docs-pt-br',
    sidebar: {
      tutorial: 'Tutorial',
      library: 'Referência da biblioteca',
      cli: 'Linha de comando',
      sqlUdfs: 'UDFs SQL',
      useCases: 'Como fazer: casos de uso',
      deploy: 'Como publicar um serviço',
      install: 'Instalação',
      models: 'Como rodar modelos pré-treinados',
      images: 'Trabalhando com imagens',
      stability: 'Estabilidade da linguagem',
      compatibility: 'O que a 1.0 promete',
      whatsNew: 'Novidades',
      about: 'Sobre',
      contributing: 'Relatar problemas e contribuir',
      security: 'Segurança',
      conduct: 'Código de conduta',
      mit: 'Licença (MIT)',
      apache: 'Licença (Apache 2.0)',
    },
    texts: {
      license: 'Esta é a licença em inglês. Só o texto em inglês tem valor legal; uma tradução seria apenas informativa.',
      olderReleases: 'As versões anteriores à {version} estão na [página em inglês]({link}).',
      reference: '{n} de {total} textos traduzidos; os demais aparecem em inglês.',
      fallback: 'Esta página ainda não foi traduzida; o conteúdo em inglês aparece abaixo.',
      pending: 'Esta seção ainda não foi traduzida; o texto em inglês aparece abaixo.',
      autoTranslated: 'Tradução automática local; revise antes de publicar.',
    },
  },
  {
    code: 'es',
    lang: 'es',
    label: 'Español',
    repo: 'docs-es',
    sidebar: {
      tutorial: 'Tutorial',
      library: 'Referencia de la biblioteca',
      cli: 'Línea de comandos',
      sqlUdfs: 'UDFs SQL',
      useCases: 'Guías prácticas: casos de uso',
      deploy: 'Cómo desplegar un servicio',
      install: 'Instalación',
      models: 'Cómo ejecutar modelos preentrenados',
      images: 'Trabajar con imágenes',
      stability: 'Estabilidad del lenguaje',
      compatibility: 'Qué promete la 1.0',
      whatsNew: 'Novedades',
      about: 'Acerca de',
      contributing: 'Informar de problemas y contribuir',
      security: 'Seguridad',
      conduct: 'Código de conducta',
      mit: 'Licencia (MIT)',
      apache: 'Licencia (Apache 2.0)',
    },
    texts: {
      license: 'Esta es la licencia en inglés. Solo el texto en inglés tiene valor legal; una traducción sería solo informativa.',
      olderReleases: 'Las versiones anteriores a la {version} están en la [página en inglés]({link}).',
      reference: '{n} de {total} textos traducidos; el resto aparece en inglés.',
      fallback: 'Esta página aún no está traducida; el contenido en inglés aparece abajo.',
      pending: 'Esta sección aún no se ha traducido; el texto en inglés aparece a continuación.',
      autoTranslated: 'Traducción automática local; revisa antes de publicar.',
    },
  },
  {
    code: 'zh-cn',
    lang: 'zh-CN',
    label: '简体中文',
    repo: 'docs-zh-cn',
    sidebar: {
      tutorial: '教程',
      library: '库参考',
      cli: '命令行',
      sqlUdfs: 'SQL UDF',
      useCases: '操作指南：用例',
      deploy: '部署服务',
      install: '安装',
      models: '运行预训练模型',
      images: '处理图像',
      stability: '语言稳定性',
      compatibility: '1.0 的承诺',
      whatsNew: '新特性',
      about: '关于',
      contributing: '报告问题与参与贡献',
      security: '安全',
      conduct: '行为准则',
      mit: '许可证（MIT）',
      apache: '许可证（Apache 2.0）',
    },
    texts: {
      license: '以下为英文许可证原文。只有英文文本具有法律效力，任何译文仅供参考。',
      olderReleases: '{version} 之前的版本见[英文页面]({link})。',
      reference: '已翻译 {total} 段中的 {n} 段，其余显示英文。',
      fallback: '此页面尚未翻译，下方显示英文内容。',
      pending: '本节尚未翻译；下方显示英文原文。',
      autoTranslated: '本地自动翻译；发布前请复核。',
    },
  },
].map((l) => ({ ...l, url: `https://github.com/telvax/${l.repo}` }));

/** A text of `locale.texts` with its `{name}` places filled from `values`. */
export function fill(text, values) {
  return text.replace(/\{(\w+)\}/g, (all, name) => (name in values ? String(values[name]) : all));
}

/** The folder that holds the repositories of the translations. */
export function translationsDir() {
  return path.resolve(process.env.TELVAX_TRANSLATIONS ?? path.join(site, '.translations'));
}

/** Where the repository of a language is, whether or not it is there. */
export function localeDir(locale) {
  return path.join(translationsDir(), locale.repo);
}

/** The languages whose repository is in the folder (it has the tour, the page every translation starts with). */
export function availableLocales() {
  return LOCALES.filter((l) => fs.existsSync(path.join(localeDir(l), 'docs', 'guide', 'tour.md')));
}
