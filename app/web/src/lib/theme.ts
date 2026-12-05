export const THEME_KEY = "breakhis-workbench:theme";

/** Light is the default; dark applies only when the reader has chosen it. */
export const THEME_SCRIPT = `(function(){try{var t=localStorage.getItem("${THEME_KEY}")==="dark"?"dark":"light";document.documentElement.setAttribute("data-theme",t)}catch(e){}})()`;
