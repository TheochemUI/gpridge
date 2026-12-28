#!/bin/bash

# Org to Markdown Exporter
# Converts an Org-mode file to Markdown format using Emacs in batch mode.
#
# Usage:
#   ./org_to_md.sh <input-org-file> [output-markdown-file]
#
# If the output file is not provided, the script uses the input file's name with a .md extension.
#
# Author: Rohit Goswami (HaoZeke)
# License: MIT
# Website: https://rgoswami.me

if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "Usage: $0 <input-org-file> [output-markdown-file]"
    exit 1
fi

# Input Org file
ORG_FILE=$1

# Output Markdown file
MD_FILE=${2:-"${ORG_FILE%.org}.md"}

# Check if the output file name is different from the input file name
if [ "${ORG_FILE%.org}.md" != "$MD_FILE" ]; then
    # Temporary Org file with the final Markdown filename
    TEMP_ORG_FILE="${MD_FILE%.md}.org"

    # Copy original Org file to temporary file
    cp "$ORG_FILE" "$TEMP_ORG_FILE"

    # Use the temporary file for exporting
    EXPORT_FILE="$TEMP_ORG_FILE"
else
    # Use the original file for exporting
    EXPORT_FILE="$ORG_FILE"
fi

# Emacs command to export Org file to Markdown
emacs --batch "$EXPORT_FILE" \
    --eval "(require 'ox-md nil t)" \
    --eval '(defun gpridge-md-link (link desc info)
      "Link to the tracked Org file when the target is an Org source."
      (let ((path (org-element-property :path link)))
        (if (and (equal (org-element-property :type link) "file")
                 (string-suffix-p ".org" path t))
            (let ((uri (org-export-file-uri path)))
              (if desc (format "[%s](%s)" desc uri) (format "<%s>" uri)))
          (org-md-link link desc info))))' \
    --eval '(defun gpridge-md-src-block (block contents info)
      (if (org-export-read-attribute :attr_md block :fenced)
          (let ((code (org-remove-indentation (org-export-format-code-default block info)))
                (language (org-element-property :language block))
                (parameters (org-element-property :parameters block))
                (fence "```"))
            (while (string-match-p (regexp-quote fence) code)
              (setq fence (concat fence "`")))
            (format "%s%s%s\n%s\n%s" fence language
                    (if parameters (concat " " parameters) "")
                    (string-trim-right code "\n+") fence))
        (org-md-example-block block contents info)))' \
    --eval '(defun gpridge-md-final-output (output _backend _info)
      (concat (string-trim-right output) "\n"))' \
    --eval "(org-export-define-derived-backend 'gpridge-md 'md
               :translate-alist '((src-block . gpridge-md-src-block)
                                  (link . gpridge-md-link))
               :filters-alist '((:filter-final-output . gpridge-md-final-output)))" \
    --eval "(org-export-to-file 'gpridge-md (org-export-output-file-name \".md\" nil))" \
    --kill

# Cleanup: remove temporary Org file if it was created
if [ -f "$TEMP_ORG_FILE" ]; then
    rm "$TEMP_ORG_FILE"
fi

# Check if Markdown file was created
if [ -f "$MD_FILE" ]; then
    echo "Exported to $MD_FILE"
else
    echo "Export failed."
fi
