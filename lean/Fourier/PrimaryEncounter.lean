import Fourier.PrimaryPadding

/-!
# The two physical signed words at a reached meeting

A kernel only sees the three cuts determined by the saved shapes
and public order, the current signed piece words and their two
characters. The theorem derives these conditions from the actual
carrier predicates used by the primary sweep.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Contents.Reading.Bank Carrier.Circuit Layout

variable {N b z : ℕ} {X : Type} {P : Plan N}

def startAt (A : Saved P b) (m : Task b) := P.a + width (volume A) m.val.pre
def xWidth (A : Saved P b) (m : Task b) := volume A m.val.x
def yWidth (A : Saved P b) (m : Task b) := volume A m.val.y

def Fits (A : Saved P b) (m : Task b) := startAt A m + (xWidth A m + yWidth A m) ≤ N

def exchange (A : Saved P b) (m : Task b) (h : Fits A m) :=
  Benes.panelPlan (startAt A m) (xWidth A m) (yWidth A m) h

theorem exchange_perm (A : Saved P b) (m : Task b) (h : Fits A m) :
    (exchange A m h).perm = step A m := by
  rw [exchange,Benes.panelPlan_perm,step,Move.run]
  erw [dif_pos h]
  rfl

theorem Called.fit {A : Saved P b} {m : Task b} {p : GroupN N} (h : Called A p m)
    (sch : Schedule b) (small : P.x + P.y ≤ b) : Fits A m := by
  obtain ⟨ms,r,tr,_⟩ := h
  have f := Chunks.width_fit A (covered sch small A)
  rw [width_perm _ tr.perm] at f
  exact step_fit f

def leftWord (A : Saved P b) (m : Task b) (z : ℕ) :=
  let q := (m.meeting z).left
  word A q.id q.band q.sign z

def rightWord (A : Saved P b) (m : Task b) (z : ℕ) :=
  let q := (m.meeting z).right
  word A q.id q.band q.sign z

structure Words (D : Action N X) (A : Saved P b) (m : Task b) (z : ℕ) (v : X → ℂ) : Prop where
  first : Chain D (m.signs z).1 v (startAt A m) (leftWord A m z) (startAt A m+xWidth A m)
  second : Chain D (m.signs z).2 v (startAt A m+xWidth A m) (rightWord A m z)
    (startAt A m+xWidth A m+yWidth A m)

variable {D : Action N X} {A : Saved P b} {m : Task b} {v : X → ℂ}

theorem Words.sums (h : Words D A m z v) :
    (leftWord A m z).sum = xWidth A m ∧ (rightWord A m z).sum = yWidth A m :=
  ⟨Nat.add_left_cancel h.first.sum,Nat.add_left_cancel h.second.sum⟩

theorem lift_signed (sch : Schedule b) (small : P.x + P.y ≤ b) (pos : 0 < z)
    {file : Bank P b} {full : Chunks.Full file} {p : GroupN N}
    (call : Called (Chunks.savedShapes file full) p m)
    (sig : input D z file p m v) :
    Words D (Chunks.savedShapes file full) m z v := by
  obtain ⟨ms,r,tr,rfl⟩ := call
  let A := Chunks.savedShapes file full
  have nd := tr.perm.nodup_iff.mp (Secondary.unique _ _ _)
  have left : Loc (volume A) m.val.x 0 P.a (current m r) (startAt A m) := by
    rw [current,loc_append];right;rw [Loc];left;exact ⟨rfl,rfl⟩
  have right : Loc (volume A) m.val.y 0 P.a (current m r) (startAt A m+xWidth A m) := by
    rw [current,loc_append];right;rw [Loc];right;rw [Loc];left;exact ⟨rfl,rfl⟩
  have one (q : Request (Key b) b)
      (h : q.Ready (carried D P b (Secondary.run N (volume A) P.a ms).perm) file v) :=
    word_chain A q.id q.band q.sign sch pos
      (physical_sign D A q.id q.band sch small tr (request_signed D file full q h))
  have f := one (m.meeting z).left sig.1
  have g := one (m.meeting z).right sig.2
  dsimp only [tag] at f g
  rw [m.first_tag,start_eq left nd] at f
  rw [m.second_tag,start_eq right nd] at g
  exact ⟨f,g⟩

/-- It is enough to implement the indicated exchange on signed words.
No condition outside that sector is used by the saved-bank proof. -/
theorem sufficient (sch : Schedule b) (small : P.x + P.y ≤ b) (pos : 0 < z)
    {K : Kernel P b X}
    (ker : ∀ A p m h v, Words D A m z v → K A p m v = D (exchange A m h).perm v) :
    Correct D z K := by
  intro file full p m v
  dsimp only
  intro call sig
  rw [← exchange_perm _ _ (call.fit sch small)]
  exact ker _ _ _ _ _ (lift_signed sch small pos call sig)

end Fourier.Primary
