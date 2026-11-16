;;; export.el --- Export orgmode docs to RST for Sphinx -*- lexical-binding: t -*-

;; Install ox-rst from MELPA if not already available
(require 'package)
(add-to-list 'package-archives '("melpa" . "https://melpa.org/packages/") t)
(package-initialize)
(unless (package-installed-p 'ox-rst)
  (package-refresh-contents)
  (package-install 'ox-rst))

(require 'org)
(require 'ox-rst)

;; A link to another page, [[file:../howto/gpneb.org][...]], should land
;; on that page's HTML. ox-rst rewrites the .org suffix of file links to
;; `org-rst-extension'; the output file names are set explicitly below,
;; so the variable only affects links.
(setq org-rst-link-org-files-as-rst t
      org-rst-extension "html")

;; Identifiers such as R_initial and n_images are code, not subscripts.
;; Write x_{i} for a subscript.
(setq org-export-with-sub-superscripts '{})

(defun gpridge-export-all ()
  "Export all orgmode files under docs/orgmode/ to RST under docs/source/."
  (let* ((script-dir (file-name-directory (or load-file-name buffer-file-name)))
         (org-dir (expand-file-name "orgmode" script-dir))
         (rst-dir (expand-file-name "source" script-dir)))
    (dolist (org-file (directory-files-recursively org-dir "\\.org$"))
      (let* ((relative (file-relative-name org-file org-dir))
             (rst-file (expand-file-name
                        (concat (file-name-sans-extension relative) ".rst")
                        rst-dir))
             (rst-parent (file-name-directory rst-file)))
        (unless (file-directory-p rst-parent)
          (make-directory rst-parent t))
        (with-current-buffer (find-file-noselect org-file)
          (org-export-to-file 'rst rst-file nil nil nil nil)
          (kill-buffer))
        (message "Exported %s -> %s" org-file rst-file)))))

(gpridge-export-all)
;; ox-rst emits page.html. Rewrite those to :doc: roles when the RST
;; page exists, so linkcheck resolves them instead of looking for a
;; source .html file. The batch is started from the repository root.
(unless (zerop (shell-command "python3 scripts/rewrite_rst_doc_links.py"))
  (error "rewrite_rst_doc_links.py failed"))
