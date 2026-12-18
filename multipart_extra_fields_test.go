package openai_test

import (
	"bytes"
	"context"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/packages/param"
)

// readFormParts returns "name=value" for fields and "name@filename" for files, in body order.
func readFormParts(t *testing.T, contentType string, body io.Reader) []string {
	t.Helper()
	_, params, err := mime.ParseMediaType(contentType)
	if err != nil {
		t.Fatal(err)
	}
	reader := multipart.NewReader(body, params["boundary"])
	var parts []string
	for {
		part, err := reader.NextPart()
		if errors.Is(err, io.EOF) {
			return parts
		}
		if err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(part)
		if err != nil {
			t.Fatal(err)
		}
		if part.FileName() != "" {
			parts = append(parts, part.FormName()+"@"+part.FileName())
		} else {
			parts = append(parts, part.FormName()+"="+string(data))
		}
	}
}

func newMultipartExtrasClient(t *testing.T, got *[]string, contentType, body string) openai.Client {
	t.Helper()
	return openai.NewClient(
		option.WithBaseURL("https://sdk.test/"),
		option.WithAPIKey("fake-key"),
		option.WithMaxRetries(0),
		option.WithHTTPClient(&http.Client{Transport: multipartScalarTransport(func(r *http.Request) (*http.Response, error) {
			*got = readFormParts(t, r.Header.Get("Content-Type"), r.Body)
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {contentType}},
				Body:       io.NopCloser(strings.NewReader(body)),
				Request:    r,
			}, nil
		})}),
	)
}

func TestMultipartExtraFields(t *testing.T) {
	var got []string
	client := newMultipartExtrasClient(t, &got, "application/json", `{"id":"file-test","text":"ok"}`)

	transcribe := func(extras map[string]any) error {
		params := openai.AudioTranscriptionNewParams{File: strings.NewReader("audio"), Model: openai.AudioModelWhisper1}
		params.SetExtraFields(extras)
		_, err := client.Audio.Transcriptions.New(context.Background(), params)
		return err
	}
	upload := func(extras map[string]any) error {
		params := openai.FileNewParams{File: strings.NewReader("data"), Purpose: openai.FilePurposeAssistants}
		params.SetExtraFields(extras)
		_, err := client.Files.New(context.Background(), params)
		return err
	}
	uploadExpiring := func(extras map[string]any) error {
		params := openai.FileNewParams{
			File:         strings.NewReader("data"),
			Purpose:      openai.FilePurposeAssistants,
			ExpiresAfter: openai.FileNewParamsExpiresAfter{Seconds: 3600},
		}
		params.SetExtraFields(extras)
		_, err := client.Files.New(context.Background(), params)
		return err
	}

	for _, test := range []struct {
		name string
		send func(map[string]any) error
		in   map[string]any
		want []string
	}{
		{
			name: "typed values",
			send: transcribe,
			in: map[string]any{
				"a": "x", "flag": true, "n": 3, "ratio": 0.01, "format": openai.AudioResponseFormatJSON,
				"meta": map[string]any{"k": "v"}, "tags": []string{"t1", "t2"}, "skipped": nil,
			},
			want: []string{
				"a=x", "file@anonymous_file", "flag=true", "format=json", "meta[k]=v",
				"model=whisper-1", "n=3", "ratio=0.01", "tags[]=t1", "tags[]=t2",
			},
		},
		{
			name: "override field",
			send: upload,
			in:   map[string]any{"purpose": openai.FilePurposeBatch, "expires_after[seconds]": 3600},
			want: []string{"expires_after[seconds]=3600", "file@anonymous_file", "purpose=batch"},
		},
		{
			// An extra replaces the whole top-level field, nested values included.
			name: "override object field",
			send: uploadExpiring,
			in:   map[string]any{"expires_after": map[string]any{"anchor": "created_at", "seconds": 7200}},
			want: []string{
				"expires_after[anchor]=created_at", "expires_after[seconds]=7200",
				"file@anonymous_file", "purpose=assistants",
			},
		},
		{
			name: "omit required field",
			send: upload,
			in:   map[string]any{"purpose": param.Omit, "z": "kept"},
			want: []string{"file@anonymous_file", "z=kept"},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			// Map order is random, so repeat to catch extras that are dropped or reordered.
			var first []string
			for range 20 {
				if err := test.send(test.in); err != nil {
					t.Fatal(err)
				}
				if first == nil {
					first = got
				} else if !slices.Equal(got, first) {
					t.Fatalf("part order changed: %q, then %q", first, got)
				}
				if sorted := slices.Sorted(slices.Values(got)); !slices.Equal(sorted, test.want) {
					t.Fatalf("parts = %q\nwant    %q", sorted, test.want)
				}
			}
		})
	}
}

// Every multipart params type sends its extras from both MarshalMultipart and MarshalMultipartTo.
func TestMultipartExtraFieldsAllParams(t *testing.T) {
	type multipartParams interface {
		SetExtraFields(map[string]any)
		MarshalMultipart() ([]byte, string, error)
		MarshalMultipartTo(*multipart.Writer) error
	}
	for name, params := range map[string]multipartParams{
		"AudioTranscriptionNewParams":        &openai.AudioTranscriptionNewParams{},
		"AudioTranslationNewParams":          &openai.AudioTranslationNewParams{},
		"AudioVoiceNewParamsBodyAudioSample": &openai.AudioVoiceNewParamsBodyAudioSample{},
		"AudioVoiceNewParamsBodyPrompt":      &openai.AudioVoiceNewParamsBodyPrompt{},
		"AudioVoiceConsentNewParams":         &openai.AudioVoiceConsentNewParams{},
		"ContainerFileNewParams":             &openai.ContainerFileNewParams{},
		"ContentProvenanceCheckNewParams":    &openai.ContentProvenanceCheckNewParams{},
		"FileNewParams":                      &openai.FileNewParams{},
		"ImageNewVariationParams":            &openai.ImageNewVariationParams{},
		"ImageEditParams":                    &openai.ImageEditParams{},
		"SkillNewParams":                     &openai.SkillNewParams{},
		"SkillVersionNewParams":              &openai.SkillVersionNewParams{},
		"UploadPartNewParams":                &openai.UploadPartNewParams{},
	} {
		t.Run(name, func(t *testing.T) {
			params.SetExtraFields(map[string]any{"n": 3})
			data, contentType, err := params.MarshalMultipart()
			if err != nil {
				t.Fatal(err)
			}
			if got := readFormParts(t, contentType, bytes.NewReader(data)); !slices.Contains(got, "n=3") {
				t.Errorf("MarshalMultipart parts = %q, want n=3", got)
			}
			var body bytes.Buffer
			writer := multipart.NewWriter(&body)
			if err := params.MarshalMultipartTo(writer); err != nil {
				t.Fatal(err)
			}
			if err := writer.Close(); err != nil {
				t.Fatal(err)
			}
			if got := readFormParts(t, writer.FormDataContentType(), &body); !slices.Contains(got, "n=3") {
				t.Errorf("MarshalMultipartTo parts = %q, want n=3", got)
			}
		})
	}
}

func TestMultipartExtraFieldsMarshalMultipartTo(t *testing.T) {
	params := openai.AudioTranslationNewParams{File: strings.NewReader("audio"), Model: openai.AudioModelWhisper1}
	params.SetExtraFields(map[string]any{"model": "custom", "temperature": 0.5})
	var body bytes.Buffer
	writer := multipart.NewWriter(&body)
	if err := params.MarshalMultipartTo(writer); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	got := slices.Sorted(slices.Values(readFormParts(t, writer.FormDataContentType(), &body)))
	want := []string{"file@anonymous_file", "model=custom", "temperature=0.5"}
	if !slices.Equal(got, want) {
		t.Fatalf("parts = %q, want %q", got, want)
	}
}

func TestMultipartStreamingKeepsExtraFields(t *testing.T) {
	var got []string
	client := newMultipartExtrasClient(t, &got, "text/event-stream", "")
	extras := map[string]any{"user_extra": "kept"}

	transcription := openai.AudioTranscriptionNewParams{File: strings.NewReader("audio"), Model: openai.AudioModelWhisper1}
	transcription.SetExtraFields(extras)
	stream := client.Audio.Transcriptions.NewStreaming(context.Background(), transcription)
	for stream.Next() {
	}
	if err := stream.Err(); err != nil {
		t.Fatal(err)
	}
	want := []string{"file@anonymous_file", "model=whisper-1", "stream=true", "user_extra=kept"}
	if sorted := slices.Sorted(slices.Values(got)); !slices.Equal(sorted, want) {
		t.Fatalf("transcription parts = %q, want %q", sorted, want)
	}

	edit := openai.ImageEditParams{
		Image:  openai.ImageEditParamsImageUnion{OfFile: strings.NewReader("image")},
		Prompt: "x",
	}
	edit.SetExtraFields(extras)
	editStream := client.Images.EditStreaming(context.Background(), edit)
	for editStream.Next() {
	}
	if err := editStream.Err(); err != nil {
		t.Fatal(err)
	}
	want = []string{"image@anonymous_file", "prompt=x", "stream=true", "user_extra=kept"}
	if sorted := slices.Sorted(slices.Values(got)); !slices.Equal(sorted, want) {
		t.Fatalf("image edit parts = %q, want %q", sorted, want)
	}

	if _, ok := extras["stream"]; ok {
		t.Fatal("streaming call modified the caller's extra fields")
	}
}
