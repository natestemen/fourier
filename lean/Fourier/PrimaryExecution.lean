import Fourier.PrimaryTransport

/-!
# The primary sweep on an arbitrary ambient action

The only local premise is equality on an actually reached signed
input. Every meeting changes the two sets of slab indices, executes
one kernel, and restores them at the transported locations. Induction
keeps the saved state acted on only by the completed band permutation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents.Reading.Bank Carrier.Circuit Layout

variable {N b : ℕ} {X : Type} {P : Plan N}

def step (A : Saved P b) (m : Task b) := (m.val.run N (volume A) P.a).perm

def current (m : Task b) (r : List Slot) := m.val.pre ++ m.val.x :: m.val.y :: r

def Called (A : Saved P b) (p : GroupN N) (m : Task b) :=
  ∃ ms r, Trace (initial false (t b) (chunks b)) ms (current m r) ∧
    p = (run N (volume A) P.a ms).perm

abbrev Kernel (P : Plan N) (b : ℕ) (X : Type) :=
  Saved P b → GroupN N → Task b → (X → ℂ) → X → ℂ

variable (D : Action N X) (z : ℕ) (K : Kernel P b X) (m : Bank P b) (full : Chunks.Full m)

def input (p : GroupN N) (t : Task b) (v : X → ℂ) :=
  (t.meeting z).SignedInput (carried D P b p) m v

def Correct :=
  ∀ (m : Bank P b) (full : Chunks.Full m) (p : GroupN N) (t : Task b) (v : X → ℂ),
    let A := Chunks.savedShapes m full
    Called A p t → input D z m p t v → K A p t v = D (step A t) v

def encounter (p : GroupN N) (task : Task b) (v : X → ℂ) :=
  let A := Chunks.savedShapes m full
  let e := task.meeting z
  e.leave (carried D P b (step A task * p)) m
    (K A p task (e.enter (carried D P b p) m v))

def execute : GroupN N → List (Task b) → (X → ℂ) → X → ℂ
  | _,[],v => v
  | p,i :: is,v => execute (step (Chunks.savedShapes m full) i * p) is
      (encounter D z K m full p i v)

def prepared (v : X → ℂ) :=
  store b (Chunks.family P (w b) D false) (Chunks.keys (chunks b)) v m

variable {D z K} (law : Law D) (sch : Schedule b) (ok : Correct D z K)
include law sch ok

theorem encountered (p : GroupN N) (i : Task b) (v : X → ℂ)
    (call : Called (Chunks.savedShapes m full) p i) :
    encounter D z K m full p i (D p (prepared D m v)) =
      D (step (Chunks.savedShapes m full) i * p) (prepared D m v) := by
  let e := i.meeting z
  have ready := e.ready m (carried_law law P b p) (independent law P b p) sch
    (fun _ => min_le_left _ _) (initial_ready law P b p m v)
  rw [encounter]
  erw [ok m full p i _ call ready]
  have cancel := e.cancel m (carried_law law P b p)
    (step_across law P b p (step (Chunks.savedShapes m full) i)) (D p (prepared D m v))
  exact cancel.trans (law.mul _ _ _)

theorem remaining (v : X → ℂ) (is : List (Task b)) {xs ys : List Slot} {ms : List Move}
    (prior : Trace (initial false (t b) (chunks b)) ms xs)
    (rest : Trace xs (is.map Subtype.val) ys) :
    let A := Chunks.savedShapes m full
    let p := (run N (volume A) P.a ms).perm
    execute D z K m full p is (D p (prepared D m v)) =
      D ((run N (volume A) P.a (is.map Subtype.val)).perm * p) (prepared D m v) := by
  induction is generalizing xs ms with
  | nil =>
    dsimp only
    rw [List.map_nil,Secondary.run,Benes.Program.perm,one_mul]
    rfl
  | cons i is ih =>
    rw [List.map_cons] at rest
    have split {u : List Slot} (h : Trace u (i.val :: is.map Subtype.val) ys) :
        ∃ r, u = current i r ∧
          Trace (i.val.pre ++ i.val.y :: i.val.x :: r) (is.map Subtype.val) ys := by
      obtain ⟨⟨p,x,y⟩,hi⟩ := i
      dsimp only [current] at h ⊢
      cases h with
      | cons tail => exact ⟨_,rfl,tail⟩
    obtain ⟨r,rfl,last⟩ := split rest
    have atHead := Trace.single i.val.pre i.val.x i.val.y r
    have tail := ih (prior.append atHead) last
    dsimp only at tail ⊢
    rw [run_append,Secondary.run,Benes.Program.perm,Secondary.run,Benes.Program.perm,one_mul] at tail
    rw [execute,encountered m full law sch ok _ i v ⟨ms,r,prior,rfl⟩,
      List.map_cons,show (run N (volume (Chunks.savedShapes m full)) P.a (i.val :: is.map Subtype.val)).perm =
        (run N (volume (Chunks.savedShapes m full)) P.a (is.map Subtype.val)).perm *
          step (Chunks.savedShapes m full) i by rfl,mul_assoc]
    exact tail

end Fourier.Primary
