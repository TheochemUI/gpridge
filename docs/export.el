;;; export.el --- Export orgmode docs to RST for Sphinx -*- lexical-binding: t -*-

;; ox-rst is fetched at a fixed upstream commit and checked against a
;; SHA-256, so a later MELPA snapshot cannot change the generated RST. The
;; first export needs network access; the copy is kept in docs/.ox-rst/.
(require 'url)

(defconst gpridge-ox-rst-commit "b73eff187eebac24b457688bfd27f09eff434860"
  "Commit of https://github.com/msnoigrs/ox-rst that the export uses.")

(defconst gpridge-ox-rst-sha256
  "17ac300861f22e62166785a8ac1b97d32bb8a131ee5ba1b7a9db8977b07e7ede"
  "SHA-256 of ox-rst.el at `gpridge-ox-rst-commit'.")

(defun gpridge-ox-rst-file (script-dir)
  "Return the path of the pinned ox-rst.el, downloading it when absent."
  (let* ((dir (expand-file-name ".ox-rst" script-dir))
         (file (expand-file-name "ox-rst.el" dir)))
    (unless (file-exists-p file)
      (make-directory dir t)
      (url-copy-file
       (format "https://raw.githubusercontent.com/msnoigrs/ox-rst/%s/ox-rst.el"
               gpridge-ox-rst-commit)
       file t))
    (let ((actual (with-temp-buffer
                    (set-buffer-multibyte nil)
                    (insert-file-contents-literally file)
                    (secure-hash 'sha256 (current-buffer)))))
      (unless (string= actual gpridge-ox-rst-sha256)
        (delete-file file)
        (error "ox-rst.el checksum mismatch: expected %s, got %s"
               gpridge-ox-rst-sha256 actual)))
    file))

(require 'org)
(load (gpridge-ox-rst-file
       (file-name-directory (or load-file-name buffer-file-name)))
      nil t)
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

;; The generated pages carry no author or date line. The login name of
;; whoever ran the export would otherwise appear below the title.
(setq org-export-with-author nil
      org-export-with-date nil
      org-export-with-email nil
      user-full-name ""
      user-mail-address "")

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
;; page exists, so Sphinx resolves them, and fail when a link names a page
;; that does not exist. The batch is started from the repository root.
(unless (zerop (shell-command "python3 scripts/rewrite_rst_doc_links.py"))
  (error "rewrite_rst_doc_links.py failed"))
