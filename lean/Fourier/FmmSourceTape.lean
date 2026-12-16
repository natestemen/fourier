import Fourier.BooleanBatch
import Fourier.FmmPowerTape

/-!
# Constructing a pair of runs directly from the coordinate tape

A point record contains a binary coordinate and charge. The charge is
one, minus one, or zero at padding. The same sequence of gates deals
with all three cases. Both headers and all p+1 powers are generated
once per point, then shared by reference among the p+1 merges.
-/

namespace Fourier.Fmm.Shared
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open Compare

@[irreducible] def span (a : Plan) := a.W+1+1
@[irreducible] def degree (a : Plan) := a.p

theorem degree_eq (a : Plan) : degree a = a.p := by unfold degree; rfl
theorem span_eq (a : Plan) : span a = a.W+1+1 := by unfold span; rfl

def headerWidth (a : Plan) := a.d+4+1
abbrev Fields (a : Plan) := (Bool × Fin (headerWidth a)) ⊕ (ℕ × Fin (span a))

structure Input (a : Plan) (n k : ℕ) where
  tape : Program n k
  z : Fin (n+k)
  one : Fin (n+k)
  coord : ℕ → Word a.d (n+k)
  charge : ℕ → Word (span a) (n+k)

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k : ℕ} {S : Strict a X Y} (p : Positions S h) (b : Band a.d)

def Staged (i : ℕ) (v : Fields a → Bool) : Prop :=
  Compare.value (fun j => v (.inl (false,j))) = 2*b.sourceKey (p.point i) ∧
  Compare.value (fun j => v (.inl (true,j))) = 1+2*b.requestKey (p.point i) ∧
  ∀ r ≤ a.p, (Compare.value (fun j => v (.inr (r,j))):ℤ) ≡
    p.charge i * b.localOffset (p.point i)^r [ZMOD 2^span a]

namespace Input
variable (I : Input a n k) (x : Bits n)

structure Encodes : Prop where
  zero : I.tape.values x I.z = false
  one : I.tape.values x I.one = true
  coord : ∀ i < 2^h, read I.tape (I.coord i) x = p.point i
  charge : ∀ i < 2^h, (read I.tape (I.charge i) x:ℤ) ≡ p.charge i [ZMOD 2^span a]

def stageEnd (l : ℕ) := ladderEnd (span a) b.1 (degree a) (headerEnd l a.d)

theorem stage_ge (l : ℕ) : l ≤ stageEnd b l :=
  (header_ge _ _).trans (ladder_ge _ _ _ _)

theorem stage_size (l : ℕ) : stageEnd b l ≤
    l + (10*(a.d+3)+1 + a.p*((a.d+1)*(span a +5*(span a+(a.d+1)))+5*span a)) := by
  have e : b.1.val + 1 ≤ a.d+1 := Nat.succ_le_succ b.1.isLt.le
  rw [stageEnd,degree_eq]
  apply (ladder_price (span a) b.1 a.p (headerEnd l a.d)).trans
  rw [headerEnd,show l+5*(a.d+3)+5*(a.d+3)+1 = l+(10*(a.d+3)+1) by ring,add_assoc]
  gcongr

def make (i : ℕ) {l : ℕ} (le : k ≤ l) (P : Program n l) : Ports (Fields a) n (stageEnd b l) :=
  let s := headers b P (lift le I.z) (lift le I.one) (lift le ∘ I.coord i)
  let g := le.trans (header_ge l a.d)
  let t := powersFrame b s.tape (lift g I.z) (lift g I.one)
    (lift g ∘ I.coord i) (lift g ∘ I.charge i) (degree a)
  let e := ladder_ge (span a) b.1 (degree a) (headerEnd l a.d)
  ⟨t.tape,Sum.elim (fun j => lift e (if j.1 then s.target j.2 else s.source j.2))
    (fun j => t.reg j.1 j.2)⟩

theorem make_keeps (i : ℕ) {l : ℕ} (le : k ≤ l) (P : Program n l) :
    Keeps P (I.make b i le P).tape :=
  (headers_keeps b P (lift le I.z) (lift le I.one) (lift le ∘ I.coord i)).trans
    (powers_keeps _ _ _ _ _ _ _) (header_ge _ _)

def stages : Arithmetic.Batch (Fields a) n k where
  endAt := fun _ => stageEnd b
  ge := fun _ => stage_ge b
  make := I.make b
  keeps := I.make_keeps b

def prepared (h : ℕ) := (I.stages b).compile I.tape I.z (2^h)

theorem prepared_keeps (h : ℕ) : Keeps I.tape (I.prepared b h).tape :=
  Batch.compile_keeps _ _ _ _

theorem prepared_size (h : ℕ) : (I.stages b).size (2^h) ≤
    k + 2^h*(10*(a.d+3)+1 + a.p*((a.d+1)*(span a +5*(span a+(a.d+1)))+5*span a)) :=
  Batch.size_le _ (fun _ _ => stage_size b)

variable {p I x} (E : Encodes p I x)
include E

theorem make_correct (i : ℕ) (hi : i < 2^h) {l : ℕ} (le : k ≤ l)
    (P : Program n l) (keep : Keeps I.tape P) :
    Staged p b i ((I.make b i le P).bits x) := by
  let s := headers b P (lift le I.z) (lift le I.one) (lift le ∘ I.coord i)
  let g := le.trans (header_ge l a.d)
  let t := powersFrame b s.tape (lift g I.z) (lift g I.one)
    (lift g ∘ I.coord i) (lift g ∘ I.charge i) (degree a)
  let e := ladder_ge (span a) b.1 (degree a) (headerEnd l a.d)
  have k₁ : Keeps I.tape s.tape := keep.trans (headers_keeps _ _ _ _ _) le
  have k₂ : Keeps s.tape t.tape := powers_keeps _ _ _ _ _ _ _
  have hh := headers_correct b P (lift le I.z) (lift le I.one) (lift le ∘ I.coord i) x
    ((keep.use le x _).trans E.zero) ((keep.use le x _).trans E.one)
  dsimp only at hh
  rw [keep.read,E.coord i hi] at hh
  refine ⟨(k₂.read e x s.source).trans hh.1,(k₂.read e x s.target).trans hh.2,?_⟩
  intro r hr
  have hc : (read s.tape (lift g ∘ I.charge i) x:ℤ) ≡ p.charge i [ZMOD 2^span a] := by
    rw [k₁.read]; exact E.charge i hi
  have q := powers_correct b s.tape (lift g I.z) (lift g I.one)
    (lift g ∘ I.coord i) (lift g ∘ I.charge i) x
    ((k₁.use g x _).trans E.zero) ((k₁.use g x _).trans E.one) hc (show r ≤ degree a by rw [degree_eq]; exact hr)
  rw [k₁.read,E.coord i hi] at q
  exact q

theorem prepared_correct (i : ℕ) (hi : i < 2^h) :
    Staged p b i (fun j => (I.prepared b h).bits x (i,j)) :=
  (I.stages b).compile_correct I.tape I.z x (Staged p b)
    (fun j hj => make_correct b E j hj) i hi

end Input
end Fourier.Fmm.Shared
