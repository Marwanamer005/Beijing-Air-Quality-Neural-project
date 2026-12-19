const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const b = await chromium.launch(); const pg = await b.newPage();
  await pg.goto('file://' + path.resolve(process.argv[2])); await pg.waitForLoadState('networkidle');
  await pg.pdf({ path: process.argv[3], format: 'Letter', preferCSSPageSize: true, printBackground: true,
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="font-size:8pt;width:100%;text-align:center;font-family:Liberation Serif,serif"><span class="pageNumber"></span></div>' });
  await b.close();
})();
