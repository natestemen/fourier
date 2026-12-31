import Fourier.StaircaseCauchyCarrier

/-!
# A public tape layout for both launch directions

A word in the secondary transfer bank occupies its old bits. Next
come the constant zero and one, two rank-exchange tables and the raw
Cauchy mass workspace. The rates of the latter already include the
installation of the catalog. The only part of the layout depending
on the geometry is the content of the classical records.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
open Fmm.Integer
namespace Deck

def append {m n k l : ℕ} {T : Type} (E : LaneMap T n m k) (v : Bits l) :
    LaneMap T n (m+l) k where
  encode := ⟨fun z => Fin.append (E.encode z) v,by
    intro x y h
    apply E.encode.injective
    funext i
    simpa only [Fin.append_left] using congrFun h (i.castAdd l)⟩
  slot := E.slot.trans ⟨Fin.castAdd l,Fin.castAdd_injective _ _⟩
  read := fun t z i j => (Fin.append_left (E.encode (t,z)) v (E.slot (i,j))).trans (E.read t z i j)
  flipAt := by
    intro t z i j
    change Fin.append (E.encode (t,Function.update z i (CliffordT.flip j (z i)))) v =
      CliffordT.flip ((E.slot (i,j)).castAdd l) (Fin.append (E.encode (t,z)) v)
    rw [E.flipAt]
    funext p
    cases p using Fin.addCases with
    | left p => simp [CliffordT.flip]
    | right p =>
      have e : Fin.natAdd m p ≠ (E.slot (i,j)).castAdd l := by simp [Fin.ext_iff]; omega
      rw [flip_other e,Fin.append_right,Fin.append_right]

variable (a : Plan)
abbrev height := h (guarded a)
abbrev slots := 2^height a
abbrev rankBits := 2+(2*(2*(slots a*Antisym.bits a)))
abbrev massBits := Physical.wires (guarded a)
def size := rankBits a + massBits a
def width := data a + size a
abbrev LaneBits (a : Plan) := Bits (Antisym.bits a)

abbrev Label := Bool ⊕ Bool × Bool × Fin (slots a) × Fin (Antisym.bits a)
def label : Label a ≃ Fin (rankBits a) :=
  (Equiv.sumCongr finTwoEquiv.symm ((Equiv.prodCongr finTwoEquiv.symm
      ((Equiv.prodCongr finTwoEquiv.symm finProdFinEquiv).trans finProdFinEquiv)).trans
        finProdFinEquiv)).trans finSumFinEquiv

def metaLoc : Fin (size a) ↪ Fin (width a) := ⟨Fin.natAdd (data a),Fin.natAdd_injective _ _⟩
def massLoc : Fin (massBits a) ↪ Fin (width a) :=
  (show Fin (massBits a) ↪ Fin (size a) from
    ⟨Fin.natAdd (rankBits a),Fin.natAdd_injective _ _⟩).trans (metaLoc a)
def rackLoc (i : Label a) := metaLoc a ((label a i).castAdd (massBits a))

def lane (v : Bits (size a)) := append (Carrier.lanes a) v

theorem read (x : Bits (rankBits a)) (y : Bits (massBits a)) (t : Particle.Seeds a)
    (z : Carrier.Cells a) (i : Label a) :
    (lane a (Fin.append x y)).encode (t,z) (rackLoc a i) = x (label a i) :=
  (Fin.append_right ((Carrier.lanes a).encode (t,z)) (Fin.append x y)
    ((label a i).castAdd (massBits a))).trans (Fin.append_left x y _)

theorem held (x : Bits (rankBits a)) (y : Bits (massBits a)) (t : Particle.Seeds a)
    (z : Carrier.Cells a) :
    (lane a (Fin.append x y)).encode (t,z) ∘ massLoc a = y := by
  funext i
  exact (Fin.append_right ((Carrier.lanes a).encode (t,z)) (Fin.append x y)
    (Fin.natAdd (rankBits a) i)).trans (Fin.append_right x y i)

theorem word_bound : Antisym.bits a ≤ 40*(guarded a).D := by
  change 40*a.round.D ≤ _
  suffices a.round.D ≤ (guarded a).D from Nat.mul_le_mul_left 40 this
  unfold guarded Plan.guarded Plan.D
  simp; omega

def machine (v : Bits (size a)) : Star.MachineAt a (width a) where
  C := Cauchy.catalog (a := guarded a) (massLoc a)
  E := lane a v
  width := word_bound a
  small := Particle.Tagged.requests a
  first := ⟨0,Nat.two_pow_pos _⟩

def physicalTable {m n h k : ℕ} (ref : Bool ⊕ Bool × Bool × Fin (2^(h+1)) × Fin n → Fin m)
    (port : Fin k × Fin n ↪ Fin m) (right : Bool) :
    Boolean.Arithmetic.Gather.Bank m 0 (h+1) n n where
  tape := .nil
  z := ref (.inl false)
  one := ref (.inl true)
  source i j := ref (.inr (right,false,i,j))
  val i j := ref (.inr (right,true,i,j))
  request i j := if hi : i.val < k then port (⟨i.val,hi⟩,j) else ref (.inl false)

def table (right : Bool) : Star.TableAt a (width a) :=
  physicalTable (h := Shared.height (guarded a)) (rackLoc a)
    ((lane a (fun _ => false)).slot) right

theorem physical_asks {m n h k : ℕ} {T : Type}
    (ref : Bool ⊕ Bool × Bool × Fin (2^(h+1)) × Fin n → Fin m)
    (E : LaneMap T n m k) (right : Bool) (small : k ≤ 2^(h+1))
    (t : T) (z : Fin k → Bits n) (i : Fin k) :
    let B := physicalTable ref E.slot right
    B.tape.values (E.encode (t,z)) ∘ B.request (Catalog.request small i) = z i := by
  funext j
  change E.encode (t,z) (if hi : i.val < k then E.slot (⟨i.val,hi⟩,j) else ref (.inl false)) = z i j
  rw [dif_pos i.isLt,E.read]

theorem asks (v : Bits (size a)) (right : Bool) (t : Particle.Seeds a) (z : Carrier.Cells a)
    (i : Fin (2^a.height)) :
    let B := table a right
    let M := machine a v
    B.tape.values (M.E.encode (t,z)) ∘ B.request (Catalog.request M.small i) = z i :=
  physical_asks (rackLoc a) (lane a v) right (Particle.Tagged.requests a) t z i

end Deck
end Fourier.Staircase.Cauchy
