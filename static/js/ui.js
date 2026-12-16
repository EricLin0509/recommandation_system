/* 全局加载态。
   页面是服务端渲染的，点击链接后浏览器只能干等响应——首个请求还要等 ItemCF
   模型构建，这段时间原本没有任何反馈。这里在顶栏挂一条进度条：提交表单或
   点站内链接时出现，新页面可见（pageshow，含往返缓存恢复）时收掉。
   只做提示，不改任何跳转行为。 */
(function () {
    "use strict";

    var bar = null;

    function ensureBar() {
        if (bar && bar.parentNode) {
            return bar;
        }
        bar = document.createElement("div");
        bar.className = "load-bar";
        bar.setAttribute("role", "status");
        bar.setAttribute("aria-label", "正在加载");
        document.body.appendChild(bar);
        return bar;
    }

    function show() {
        ensureBar().classList.add("is-active");
    }

    function hide() {
        if (bar) {
            bar.classList.remove("is-active");
        }
        var busy = document.querySelectorAll(".is-loading");
        for (var i = 0; i < busy.length; i++) {
            busy[i].classList.remove("is-loading");
            busy[i].disabled = false;
        }
    }

    /* 新标签页、下载、页内锚点、邮件链接和修饰键点击都不会离开当前页，
       给它们挂进度条只会留下一条永远不结束的线。 */
    function navigatesAway(link, event) {
        if (!link) {
            return false;
        }
        if (link.target && link.target !== "_self") {
            return false;
        }
        if (link.hasAttribute("download")) {
            return false;
        }
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) {
            return false;
        }
        var href = link.getAttribute("href") || "";
        return href !== "" && !/^(#|mailto:|tel:|javascript:)/i.test(href);
    }

    document.addEventListener("click", function (event) {
        if (event.defaultPrevented) {
            return;
        }
        var link = event.target.closest ? event.target.closest("a") : null;
        if (navigatesAway(link, event)) {
            show();
        }
    });

    document.addEventListener("submit", function (event) {
        if (event.defaultPrevented) {
            return;
        }
        show();

        var form = event.target;
        var button =
            event.submitter ||
            form.querySelector("button[type=submit], input[type=submit], button");
        if (!button) {
            return;
        }
        /* 推迟一帧再锁按钮：submit 事件还没走完，此刻禁用可能让表单少带字段；
           顺带把"某个处理器 preventDefault 了"的情况排除掉。 */
        window.setTimeout(function () {
            if (event.defaultPrevented) {
                hide();
                return;
            }
            button.classList.add("is-loading");
            button.disabled = true;
        }, 0);
    });

    window.addEventListener("pageshow", hide);
})();