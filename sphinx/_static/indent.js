
$(function(){
    /* If a user-produced definition list, apply dl-horizontal. */
    if($("dl").attr("class") == "") {
        $("dl").addClass("dl-horizontal");
    }
    /* Otherwise, this is a `sphinx` definition list for class /
     * function / etc documentation.  Apply some padding instead. */
    else {
        $("dl").children("dd").css({"padding-left": "4%"});
    }
});
